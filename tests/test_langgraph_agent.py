import ai_agents_langgraph as agent_mod


def test_decode_mime_words_plain_text():
    assert agent_mod.decode_mime_words("Pothole Complaint #123") == "Pothole Complaint #123"


def test_prepare_email_body_formats_fields():
    complaint = {
        "user_email": "yash@example.com",
        "contact": "9876543210",
        "latitude": 28.61,
        "longitude": 77.20,
    }
    template = "Name={name}; Email={email}; Contact={contact}; Addr={address}"
    rendered = agent_mod.prepare_email_body(complaint, template)
    assert rendered == "Name=yash; Email=yash@example.com; Contact=9876543210; Addr=Lat: 28.61, Lon: 77.2"


def test_send_real_email_skips_when_unconfigured(monkeypatch):
    monkeypatch.setattr(agent_mod, "get_email_config", lambda: ("", "", ""))
    result = agent_mod.send_real_email.invoke({"subject": "Test", "body": "Body"})
    assert "missing email configuration" in result


def test_langgraph_agent_skip_email_path(monkeypatch):
    monkeypatch.setattr(agent_mod, "get_email_config", lambda: ("", "", ""))
    executor = agent_mod.build_langgraph_agent()
    result = executor.invoke({"template": "", "skip_email": True})
    assert result["status"] == "Email skipped"
    assert "missing email configuration" in result["reply_check"]
