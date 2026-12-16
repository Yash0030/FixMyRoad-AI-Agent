# 🛣 FixMyRoad - Pothole Detection & Reporting System Using Agentic AI🚧

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8+-green.svg)
![Flask](https://img.shields.io/badge/flask-2.0+-red.svg)
![MongoDB](https://img.shields.io/badge/mongodb-atlas-green.svg)

## 📋 Overview

FixMyRoad is an intelligent pothole detection and reporting system that uses machine learning to identify, verify, and prioritize road damage issues. The platform allows citizens to report road problems while providing authorities with data-driven insights to efficiently allocate repair resources based on damage severity.

## ✨ Key Features

- *🔍 AI-Powered Pothole Detection*: Automatically validates and classifies road damage from user-submitted photos
- *📊 Smart Prioritization Algorithm*: Ranks issues based on damage severity, community votes, and other factors
- *🗺 Interactive Mapping*: Displays verified potholes on an interactive map for easy location tracking
- *🔄 Community Engagement*: Allows users to upvote/downvote issues to improve prioritization
- *👨‍💻 Admin Dashboard*: Provides AI Agents tools to manage reported issues
- *🌉 Bridge Health Prediction*: Estimates bridge lifespan based on various structural parameters

## 🛠 Technology Stack

- *Backend*: Flask (Python)
- *Database*: MongoDB Atlas
- *ML Integration*: Roboflow API (pothole detection)
- *Computer Vision*: OpenCV, Supervision
- *Data Processing*: NumPy, scikit-learn
- *Frontend*: HTML/CSS/JavaScript, Bootstrap
- *Visualization*: Interactive maps and data visualization
- *LangGraph*: For building simple AI agents to handle manual Admin work

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- MongoDB Atlas account
- Roboflow API key

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Yash0030/FixMyRoad-AI-Agent.git
   cd FixMyRoad-AI-Agent
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up environment variables:
   ```bash
   cp .env.example .env
   ```
   Fill in `MONGODB_URI`, `ROBOFLOW_API_KEY`, `CLOUDINARY_*`, `SENDER_EMAIL`, `APP_PASSWORD`, `TARGET_EMAIL`, `FLASK_SECRET_KEY`, `ADMIN_EMAIL`, and `ADMIN_PASSWORD`.

4. Run the application:
   ```bash
   python app.py
   ```

5. Access the application at http://localhost:5000

### Running with Docker

```bash
docker build -t fixmyroad-ai-agent .
docker run --env-file .env -p 5000:5000 fixmyroad-ai-agent
```

### Running Tests

```bash
pip install pytest
pytest -v
```

## 🏗 Architecture

```mermaid
flowchart LR
    Citizen[Citizen Browser] -->|Upload Image & GPS| Flask[Flask Web App]
    Flask -->|Image Storage| Cloudinary[Cloudinary CDN]
    Flask -->|Pothole Detection| Roboflow[Roboflow Vision API]
    Flask -->|Lifespan Prediction| BridgeML[Scikit-Learn / XGBoost Bridge Model]
    Flask -->|Store & Rank Priority| Mongo[(MongoDB Atlas)]
    Admin[Admin Dashboard] -->|Trigger Workflow| LG[LangGraph Agent]
    LG -->|Dispatch Complaint| SMTP[Gmail SMTP]
    IMAP[Gmail IMAP] -->|Poll Authority Replies| LG
    LG -->|Mark Resolved| Mongo
```

## 📱 Usage

### For Citizens

1. *Create an Account*: Register with your email and personal details
2. *Report Potholes*: Take a photo of road damage and submit with location details
3. *Track Status*: Monitor the status of your submitted reports
4. *Community Engagement*: Upvote/downvote reports to improve prioritization
5. *View Map*: See all reported issues on an interactive map

### For Administrators

1. *Login*: Use admin credentials to access the dashboard
2. ![AI agent workflow](https://github.com/user-attachments/assets/3d56cef6-962e-468a-a661-01617ef50715)


## 📊 How It Works

1. *Image Upload*: User uploads a photo of a pothole with location data
2. *AI Verification*: Our ML model analyzes the image to detect potholes
3. *Damage Assessment*: System calculates severity based on size and number of potholes
4. *Priority Calculation*: Algorithm combines damage severity, community votes, and other factors
5. *Notification*: Authorities receive prioritized lists of issues for efficient resolution

## 🔒 Security Features

- Password hashing with Bcrypt
- Secure session management
- Input validation to prevent injection attacks
- Authorized access controls for admin features

## 📁 Project Structure

```
FixMyRoad-AI-Agent/
├── .github/workflows/ci.yml   # Automated pytest CI pipeline
├── ai_agents_langgraph.py     # LangGraph email dispatch & reply-resolution agent
├── app.py                     # Flask application & ML inference routes
├── Dockerfile                 # Container image definition
├── models/                    # Serialized ML model & encoders for bridge analysis
├── requirements.txt           # Python dependencies
├── static/                    # Static assets (CSS, JS, images)
├── templates/                 # Jinja2 HTML templates
└── tests/                     # Automated pytest unit & route tests
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (git checkout -b feature/amazing-feature)
3. Commit your changes (git commit -m 'Add some amazing feature')
4. Push to the branch (git push origin feature/amazing-feature)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Roboflow for providing the object detection API
- MongoDB Atlas for database services
- All contributors who have helped shape this project


## 📞 Contact
Yash Kumar Saini - [GitHub](https://github.com/Yash0030) - syash6662@gmail.com
Project Link: [https://github.com/Yash0030/FixMyRoad-AI-Agent](https://github.com/Yash0030/FixMyRoad-AI-Agent)
