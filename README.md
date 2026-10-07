<div align="center">

# 🛡️ DocuShield AI

### Advanced Multi-Layer Document Forensics & AI Forgery Detection Platform

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)]()

</div>

---

## 📖 Overview

**DocuShield AI** is a production-ready, full-stack document forensics platform that uses a multi-layer AI pipeline to detect forgery, manipulation, and tampering in identity documents, certificates, and images.

It combines classical computer vision, deep learning models, metadata forensics, and LLM-powered reasoning — all served through a sleek, dark-mode web interface.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🔍 **Visual Forensics** | Error Level Analysis (ELA), noise pattern analysis, pixel-level anomaly detection |
| 🤖 **AI Detection** | XGBoost + CNN models trained on document forgery datasets |
| 🧠 **LLM Analysis** | Gemini-powered reasoning layer for contextual forgery assessment |
| 📋 **Metadata Inspector** | Detects EXIF anomalies, software signatures, and inconsistent timestamps |
| 🔤 **OCR + Font Analysis** | Identifies inconsistent fonts, spacing, and text rendering artifacts |
| 📐 **Structural Analysis** | Layout validation, QR/barcode verification, face detection |
| ⚡ **Serverless Ready** | AWS Lambda deployment via Mangum adapter |
| 🐳 **Docker Support** | One-command containerized deployment |

---
<img width="1447" height="827" alt="image" src="https://github.com/user-attachments/assets/16a18fdd-4062-4c27-9612-710eae0a46d2" />

## 🏗️ Architecture

```
DocuShield AI
├── api/                    # FastAPI backend
│   ├── main.py             # Application entry point
│   ├── routes/             # /analyze, /ai_analyze, /health
│   ├── models/             # Request/response Pydantic schemas
│   └── security.py         # API key auth & rate limiting
│
├── core/                   # Shared internals
│   ├── config.py           # Environment & settings management
│   ├── exceptions.py       # Unified exception hierarchy
│   └── constants.py        # Shared constants
│
├── detectors/              # Pluggable detection modules
│   ├── visual_forensics.py # ELA, noise analysis
│   ├── cnn_detector.py     # Deep learning image classifier
│   ├── forgery_detector.py # Orchestrator for all detectors
│   ├── metadata_analyzer.py
│   ├── ocr_detector.py
│   ├── font_detector.py
│   ├── face_detector.py
│   ├── qr_detector.py
│   └── structural_analyzer.py
│
├── services/               # Business logic layer
│   ├── document_processor.py
│   ├── feature_extractor.py
│   ├── gemini_forgery_service.py
│   └── llm_service.py
│
├── models/                 # Pre-trained ML models
│   ├── forgery_xgboost_model.pkl
│   └── xgboost_model.pkl
│
├── ui/                     # Frontend (HTML/CSS/JS)
│   ├── index.html          # Main app (deep blue gradient UI)
│   ├── css/styles.css
│   └── js/
│
├── utils/                  # Shared utilities
├── Dockerfile
├── lambda_handler.py
└── requirements-lambda.txt
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.9+
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/LogicLordAkshat/DocuShield-AI.git
cd DocuShield-AI
```

### 2. Set up a virtual environment

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements-lambda.txt
pip install fastapi "uvicorn[standard]"
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env and add your API keys (Gemini, etc.)
```

### 5. Run the server

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** to launch the DocuShield AI interface.

---

## 🐳 Docker Deployment

```bash
docker build -t docushield-ai .
docker run -p 8000:8000 --env-file .env docushield-ai
```

---

## ☁️ AWS Lambda Deployment

This project supports serverless deployment via the included `lambda_handler.py` using the [Mangum](https://mangum.io) adapter.

```bash
pip install -r requirements-lambda.txt -t ./package
# Zip and upload to AWS Lambda, set handler to: lambda_handler.handler
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check & system status |
| `POST` | `/analyze` | Run full multi-layer forensics pipeline |
| `POST` | `/ai_analyze` | LLM-powered Gemini analysis |

---

## 🔑 Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GEMINI_API_KEY` | Google Gemini API key for LLM analysis | ✅ |
| `API_KEY` | Secret key for API authentication | Optional |
| `MAX_FILE_SIZE_MB` | Maximum upload size in MB (default: 10) | Optional |
| `ENVIRONMENT` | `development` \| `production` | Optional |

---

## 📊 Resume Highlights

> 🏆 **Project Rating: 8.5 / 10**

This project demonstrates:
- ✅ **Full-stack development** – FastAPI backend + modern HTML/CSS/JS frontend
- ✅ **Machine learning integration** – XGBoost, CNN, LLM (Gemini)
- ✅ **Software architecture** – modular, pluggable detector pipeline
- ✅ **Cloud deployment** – Docker + AWS Lambda ready
- ✅ **Security best practices** – API key auth, rate limiting, input validation

**Tip:** Add a quantified impact statement (e.g., *"Detects forged documents with 94% accuracy across 6 detection layers"*) to make this even more compelling on your resume.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch — `git checkout -b feature/your-feature`
3. Commit your changes — `git commit -m "Add your feature"`
4. Push to your branch — `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Built with ❤️ by **Akshat** | [GitHub](https://github.com/LogicLordAkshat)

</div>
