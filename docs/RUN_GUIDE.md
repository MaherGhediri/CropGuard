# CropGuard — Step-by-Step Run & Oral Defense Guide

## 1. Quick Start with Docker Compose (Recommended)
1. Start **Docker Desktop** on Windows.
2. From `C:\Users\az\.gemini\antigravity\scratch\cropguard`, run:
   ```powershell
   docker compose up --build
   ```
3. Open your browser:
   - **Frontend UI:** http://localhost:3000
   - **Backend Swagger Docs:** http://localhost:8000/docs
   - **Health Check:** http://localhost:8000/health

---

## 2. Running Locally (Without Docker)
### Backend (FastAPI)
```powershell
cd C:\Users\az\.gemini\antigravity\scratch\cropguard
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Tests & Linting
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

### Prefect Retraining Flow (Dry-Run / Smoke Test)
```powershell
.\.venv\Scripts\python.exe -m cropguard.pipelines.retrain_flow --skip-train
```

---

## 3. Running Full Model Training (When Ready)
Currently, `models/cropguard_model.onnx` is from the 1-epoch `--max-samples` smoke test.

- **Option A — Overnight on Laptop CPU:**
  ```powershell
  .\.venv\Scripts\python.exe -m cropguard.training.train --config configs/params.yaml --model baseline
  .\.venv\Scripts\python.exe -m cropguard.training.train --config configs/params.yaml --model advanced
  .\.venv\Scripts\python.exe -m cropguard.training.evaluate --config configs/params.yaml
  .\.venv\Scripts\python.exe -m cropguard.inference.export_onnx --config configs/params.yaml
  ```
- **Option B — Google Colab GPU (Fastest):**
  1. Upload the repo (or clone it) in Colab with a T4 GPU runtime.
  2. Run the same `train.py` (baseline + advanced), `evaluate.py`, and `export_onnx.py` commands.
  3. Copy `models/*.pt`, `models/cropguard_model.onnx*`, `models/model_metadata.json`, and `reports/*.json` back into your local `models/` and `reports/` folders.
