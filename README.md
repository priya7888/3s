# 🛡️ AI-Powered Safety Intelligence & SIF Precursor Detection Platform

**Smart India Hackathon — Problem Statement 165**

An end-to-end industrial safety intelligence platform engineered to detect **Serious Injury & Fatality (SIF)** precursors, uncover weak signals, and surface high-risk safety patterns before incidents occur.

---

## 🚀 Overview

Traditional safety reporting often reacts after an incident happens. This platform shifts safety management from reactive to proactive by combining:
- **AI/ML Precursor Detection:** Classifies safety reports and flags early-warning SIF indicators.
- **Weak Signal & Correlation Engine:** Identifies subtle, recurring hazards across departments, locations, and time.
- **Interactive Safety Dashboard:** Visualizes risk trends, geospatial incident hotspots, and response task workflows in real time.
- **Bulk Report Ingestion:** Supports single-report submission and bulk CSV/Excel uploads.

---

## ✨ Key Features

- **SIF Precursor Intelligence:** Automated detection and scoring of high-potential safety precursors.
- **Weak Signal Analysis:** Surfaces emerging risks and correlated patterns across historical and live reports.
- **Interactive Analytics & Geospatial Mapping:** Dynamic charts and location-based hazard visualization.
- **Response Task Management:** Assign, track, and resolve corrective actions directly from flagged reports.
- **Bulk Data Import:** Upload and process batch safety reports via CSV/Excel (`sample_bulk_5_reports.csv` included).
- **Role-Based Authentication & Feedback Loop:** Secure access with continuous model/feedback refinement.

---

## 🛠️ Tech Stack

### Frontend
- **Framework:** React 19, Vite 6
- **Styling:** Tailwind CSS v4
- **Visualization & UI:** Recharts, Leaflet, Lucide React
- **Data Handling:** SheetJS (`xlsx`)

### Backend
- **Framework:** Python, FastAPI
- **ORM / Database:** SQLAlchemy
- **API Modules:** Auth, Reports, Analysis, SIF Intelligence, Weak Signals, SIF Precursors, Response Tasks, Dashboard, Feedback

### Machine Learning & Data
- **Language:** Python
- **Pipeline:** Custom ML training, evaluation, and inference scripts (`ml/`, `models/`, `training/`, `training_data/`)

---

## 📁 Project Structure

```text
3s/
├── backend/                 # FastAPI backend application & tests
│   └── app/
│       ├── ai_services/     # AI/ML inference integrations
│       ├── routers/         # API endpoints (auth, reports, analysis, sif_intelligence, etc.)
│       ├── models/          # SQLAlchemy database models
│       ├── schemas/         # Pydantic request/response schemas
│       ├── services/        # Business logic & correlation engine
│       └── main.py          # FastAPI entry point
├── frontend/                # Frontend source files
├── ml/                      # ML data, models, results, and scripts
├── models/                  # Saved/trained model artifacts
├── training/                # Model training pipelines
├── training_data/           # Datasets for training & validation
├── scripts/                 # Utility scripts
├── tests/                   # Project test suites
├── package.json             # Frontend dependencies & scripts
└── sample_bulk_5_reports.csv # Sample CSV for bulk report upload
```

---

## ⚙️ Getting Started

### Prerequisites
- **Node.js** (v18+ recommended)
- **Python** (v3.10+ recommended)

### 1. Clone the Repository
```bash
git clone https://github.com/priya7888/3s.git
cd 3s
```

### 2. Start the Backend (FastAPI)
```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install fastapi uvicorn sqlalchemy pydantic
uvicorn app.main:app --reload
```
The API will be available at `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`).

### 3. Start the Frontend (React + Vite)
In a new terminal from the project root:
```bash
npm install
npm run dev
```
The web app will be available at `http://localhost:5173`.

---

## 🧪 Running Tests
```bash
cd backend
pytest
```
