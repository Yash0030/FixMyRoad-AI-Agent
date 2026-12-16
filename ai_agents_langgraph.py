from datetime import datetime
import email
from email.header import decode_header
import imaplib
import os
import re
from typing import Optional, Tuple, TypedDict

from bson import ObjectId
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph
from pymongo import MongoClient
import yagmail

load_dotenv()

_mongo_client: Optional[MongoClient] = None
_agent_executor = None


def get_email_config() -> Tuple[str, str, str]:
    """Return sender email, app password, and target email from environment variables."""
    return (
        os.getenv("SENDER_EMAIL", ""),
        os.getenv("APP_PASSWORD", ""),
        os.getenv("TARGET_EMAIL", ""),
    )


def get_collections():
    """Lazily initialize MongoDB client and return active/resolved complaint collections."""
    global _mongo_client
    if _mongo_client is None:
        mongodb_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        if not mongodb_uri:
            raise ValueError("MONGODB_URI environment variable must be set.")
        _mongo_client = MongoClient(mongodb_uri)

    db_name = os.getenv("DB_NAME", "pothole_app")
    db = _mongo_client[db_name]
    complaints_col = db[os.getenv("COMPLAINT_COLLECTION", "complaints")]
    resolved_col = db[os.getenv("RESOLVED_COLLECTION", "resolved_complaints")]
    return complaints_col, resolved_col


class AgentState(TypedDict, total=False):
    template: str
    status: str
    skip_email: bool
    complaint_id: str
    reply_check: str


def decode_mime_words(s):
    """Decode MIME-encoded subject line."""
    decoded_parts = decode_header(s)
    return "".join(
        part.decode(enc or "utf-8") if isinstance(part, bytes) else part
        for part, enc in decoded_parts
    )


def prepare_email_body(complaint, template):
    """Format complaint details into the configured email template."""
    return template.format(
        name=complaint["user_email"].split("@")[0],
        email=complaint["user_email"],
        contact=complaint["contact"],
        address=f"Lat: {complaint['latitude']}, Lon: {complaint['longitude']}",
    )


@tool
def send_real_email(subject: str, body: str) -> str:
    """Send a formal email with subject and body to the target Gmail using Yagmail."""
    sender_email, app_password, target_email = get_email_config()
    if not all([sender_email, app_password, target_email]):
        return "Email skipped: missing email configuration"

    try:
        yag = yagmail.SMTP(sender_email, app_password)
        yag.send(to=target_email, subject=subject, contents=body)
        return "sent"
    except Exception as e:
        return f"Email failed: {e}"


@tool
def check_reply_and_resolve(_: str = "", max_emails: int = 10) -> str:
    """Checks up to `max_emails` unread emails for resolution keywords and resolves matching complaints."""
    sender_email, app_password, _ = get_email_config()
    if not sender_email or not app_password:
        return "Email check skipped: missing email configuration"

    mail = None
    try:
        complaints_col, resolved_col = get_collections()
        mail = imaplib.IMAP4_SSL("imap.gmail.com")
        mail.login(sender_email, app_password)
        mail.select("inbox")

        _, data = mail.search(None, "UNSEEN")
        email_ids = data[0].split()

        if not email_ids:
            return "No new unread emails."

        email_ids = email_ids[-max_emails:]
        resolution_keywords = ["resolved", "done", "fixed", "completed", "solved"]
        resolved_count = 0

        for eid in reversed(email_ids):
            _, msg_data = mail.fetch(eid, "(RFC822)")
            raw_email = msg_data[0][1]
            msg = email.message_from_bytes(raw_email)

            subject = decode_mime_words(msg.get("subject", ""))
            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain" and not part.get("Content-Disposition"):
                        charset = part.get_content_charset() or "utf-8"
                        body += part.get_payload(decode=True).decode(charset, errors="replace")
            else:
                charset = msg.get_content_charset() or "utf-8"
                body = msg.get_payload(decode=True).decode(charset, errors="replace")

            if any(keyword in body.lower() for keyword in resolution_keywords):
                match = re.search(r"Complaint\s+#([a-f0-9]{24})", subject)
                if match:
                    complaint_id = match.group(1)
                    complaint = complaints_col.find_one({"_id": ObjectId(complaint_id)})

                    if complaint:
                        complaint["status"] = "Resolved"
                        complaint["resolution_date"] = datetime.now()
                        resolved_col.insert_one(complaint)
                        complaints_col.delete_one({"_id": ObjectId(complaint_id)})
                        resolved_count += 1

        return f"{resolved_count} complaints resolved from email replies."
    except Exception as e:
        return f"Email check failed: {e}"
    finally:
        if mail is not None:
            try:
                mail.logout()
            except Exception:
                pass


def get_llm() -> Optional[ChatGoogleGenerativeAI]:
    """Lazily construct the Gemini chat model only when GOOGLE_API_KEY is configured."""
    if not os.getenv("GOOGLE_API_KEY"):
        return None
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))


def build_langgraph_agent():
    """Build and compile the LangGraph complaint notification and resolution workflow."""

    def fetch_and_format(state):
        if state.get("skip_email", False):
            return {**state, "status": "Email skipped"}

        complaints_col, _ = get_collections()
        complaint = complaints_col.find_one(
            {
                "complaint_approved_by_admin": False,
                "validated_by_model": 1,
            }
        )
        if not complaint:
            return {**state, "status": "No complaints found"}

        complaint_id = str(complaint["_id"])
        complaint["id"] = complaint_id
        formatted = prepare_email_body(complaint, state["template"])

        send_real_email.invoke(
            {
                "subject": f"Pothole Complaint #{complaint_id}",
                "body": formatted,
            }
        )

        complaints_col.update_one(
            {"_id": ObjectId(complaint_id)},
            {
                "$set": {
                    "complaint_approved_by_admin": True,
                    "status": "Approved by Admin",
                    "approval_date": datetime.now(),
                }
            },
        )
        return {**state, "complaint_id": complaint_id, "status": "Email sent"}

    def check_reply_node(state):
        result = check_reply_and_resolve.invoke({"max_emails": 10})
        return {**state, "reply_check": result}

    graph = StateGraph(AgentState)
    graph.add_node("process_complaint", fetch_and_format)
    graph.add_node("check_reply", check_reply_node)
    graph.set_entry_point("process_complaint")
    graph.add_edge("process_complaint", "check_reply")
    graph.set_finish_point("check_reply")

    return graph.compile()


def get_agent_executor():
    """Return the lazily compiled LangGraph agent executor."""
    global _agent_executor
    if _agent_executor is None:
        _agent_executor = build_langgraph_agent()
    return _agent_executor

