# SafetyAI — AI-Powered Safety Intelligence Platform

AI-Powered SIF (Serious Injury and Fatality) Precursor Detection & Safety Intelligence Platform.

## Project Structure

- `frontend/` — React 19 + Vite 6 + Tailwind CSS v4 web application (`src/pages`, `src/components`, `src/context`, `src/services`, `src/data`, `src/assets`)
- `backend/` — FastAPI backend (`app/main.py`, `app/routers/`, `app/services/`, `app/ai_services/`, `app/models/`, `app/schemas/`)
- `ml/`, `models/`, `training/`, `training_data/` — ML models and training scripts/data
- `scripts/` — Utility scripts (e.g., `compare_scoring_models.py`)
- `tests/` — Test suites

## Key Backend Modules

Located in `backend/app/routers/`:
- `auth.py` — Authentication
- `reports.py` — Safety reports
- `analysis.py` — Safety & AI analysis
- `sif_intelligence.py` — SIF intelligence
- `sif_precursors.py` — SIF precursor detection
- `weak_signals.py` — Weak signal detection
- `dashboard.py` — Dashboard metrics
- `feedback.py` — Feedback
- `response_tasks.py` — Response tasks

## Getting Started

### Prerequisites

- Node.js & npm
- Python 3.x with `fastapi` and `uvicorn` installed

### 1. Install Frontend Dependencies

```bash
npm install
```

### 2. Start the Backend Server

From the `backend/` directory:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The API will be available at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

### 3. Start the Frontend Dev Server

From the repository root:

```bash
npm run dev
```

The frontend runs on `http://localhost:3000` and proxies `/api` requests to `http://127.0.0.1:8000` (configured in `vite.config.js`).

### Build for Production

```bash
npm run build
```
