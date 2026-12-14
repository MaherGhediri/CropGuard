# CropGuard — Two-Validation Cheat Sheet (Deep Learning & MLOps)

> Use **Part A** for your **Deep Learning** teacher and **Part B** for your **MLOps** teacher. Each section includes the exact technical details and a **live demo checklist** of what to show.

---

# Part A: Deep Learning Validation

## 1. Dataset & Data Hygiene
- **Dataset:** PlantVillage Tomato Leaf subset (`18,160` raw images, `10` classes: 9 diseases + 1 healthy, CC BY-SA 3.0).
- **Deduplication & Leakage Prevention (`validate_and_split.py`):**
  - Removed `14` exact SHA-256 duplicates.
  - Grouped `51` perceptual-hash (pHash) near-duplicate clusters so similar images never leak across splits.
  - **Final clean dataset:** `18,146` images.
- **Deterministic Stratified Splits:**
  - `Train`: `12,699` | `Val`: `2,722` | `Test`: `2,725` (`test.csv` kept strictly untouched until final evaluation).
- **Class Imbalance:** `14.36x` ratio between largest and smallest class → handled with **class-weighted Cross-Entropy loss** computed strictly on `Train`.

## 2. Model Architectures (`src/cropguard/training/models.py`)
1. **Baseline — `SimpleCNN`:**
   - Custom 3-block convolutional network trained from scratch.
   - **Why include it?** Establishes a lower-bound benchmark to prove transfer learning adds real value.
2. **Advanced — `DenseNet121` (Transfer Learning):**
   - Pretrained on ImageNet, fine-tuned for 10 tomato classes.
   - **Why DenseNet121?** Dense connections reuse features across layers, reduce vanishing gradients, and achieve high accuracy with ~8M parameters (fast on CPU).

## 3. Training, Evaluation & Explainability
- **Training Hygiene (`train.py`, `datasets.py`):**
  - Training-only augmentation (flips, rotations, color jitter); deterministic resize/normalization for Val/Test.
  - Early stopping & validation-based checkpointing (`macro_f1` / `val_loss`).
- **Evaluation (`evaluate.py`):**
  - Accuracy, Macro Precision/Recall/F1 (crucial due to `14.36x` imbalance), per-class F1, confusion matrix, and loss curves.
- **Grad-CAM Explainability (`gradcam.py`):**
  - Computes gradients of the predicted class score w.r.t. the last convolutional layer to highlight influential leaf regions.
  - **Mandatory Academic Caveat:** Grad-CAM is an *explanatory visualization*, **not** proof of causal reasoning. PlantVillage images are lab-captured, so field generalization is not guaranteed.
- **ONNX Export (`export_onnx.py`):**
  - Exported best PyTorch model to `models/cropguard_model.onnx` and verified numerical parity (`atol`/`rtol` in `tests/test_onnx.py`).

## 4. What to Show the Deep Learning Teacher
1. **Code:** `src/cropguard/training/models.py` (`SimpleCNN` vs `DenseNet121`), `datasets.py` (train-only augmentation), `gradcam.py`.
2. **Metrics & Plots:** `reports/baseline_simple_cnn_val_metrics.json` vs `reports/advanced_densenet121_val_metrics.json` (and confusion matrix / test metrics).
3. **MLflow UI (`http://127.0.0.1:5000`):** Compare Baseline vs DenseNet121 loss curves, accuracy, and macro-F1 side-by-side.
4. **Live Grad-CAM (`http://localhost:3000`):** Upload a diseased leaf image and show the predicted class, 10 class probabilities, and Grad-CAM heatmap overlay.

---

# Part B: MLOps Validation

## 1. Reproducibility & Data Versioning (DVC)
- **DVC (`dvc.yaml`, `.dvc/`):**
  - Tracks large datasets (`data/raw/plantvillage_tomato`) and splits (`data/splits`) without committing binaries to Git.
  - Defines a 5-stage reproducible pipeline: `validate_split → train_baseline → train_advanced → evaluate → export_onnx`.

## 2. Experiment Tracking & Model Registry (MLflow)
- **MLflow (`mlflow.db`, `mlruns/`):**
  - Logs hyperparameters, metrics, and checkpoints for every run.
  - **Model Registry:** Manages model versions and the `@production` alias so serving is decoupled from training.

## 3. Orchestration & Conditional Promotion (Prefect)
- **Prefect (`src/cropguard/pipelines/retrain_flow.py`):**
  - Pipeline: `validate → train → evaluate → conditional_promote`.
  - **Safety Gate:** A candidate model is only promoted to `@production` if it beats `min_accuracy` and `min_macro_f1` thresholds in `configs/params.yaml`; otherwise, the current production model is preserved.

## 4. Serving, UI & Containerization
- **FastAPI Backend (`backend/app/`):**
  - `GET /health`, `GET /model/metadata`, `POST /predict` (ONNX Runtime CPU), `POST /predict/visualize` (ONNX + Grad-CAM).
  - Strict Pydantic v2 schemas, upload size/MIME/image validation, structured JSONL prediction logging (`logs/predictions.jsonl`, no raw images saved).
- **React + Vite Frontend (`frontend/`):**
  - Drag-and-drop upload, sorted probability bars, latency (ms), Grad-CAM overlay, and error handling (API offline, 503 model not loaded).
- **Docker Compose (`docker-compose.yml`, `backend/Dockerfile`, `frontend/Dockerfile`):**
  - One-command startup (`docker compose up --build`) serving Frontend on `:3000` and Backend on `:8000`.

## 5. Monitoring & Automated Testing
- **Drift Monitoring (`src/cropguard/monitoring/drift.py`):**
  - Computes **PSI** (Population Stability Index) on prediction confidence and class distribution shifts.
  - **Key Caveat:** Unlabeled prediction drift is an *operational signal*, **not** proof of accuracy degradation (true accuracy requires delayed ground-truth labels).
- **Automated Tests (`pytest` + `ruff`):**
  - Offline unit/integration tests for splits, training, ONNX parity, FastAPI endpoints, Prefect promotion gate, and drift reports.

## 6. What to Show the MLOps Teacher
1. **Docker Compose (`http://localhost:3000` & `http://localhost:8000/docs`):** Show the live containerized React UI + FastAPI Swagger docs.
2. **MLflow UI (`http://127.0.0.1:5000`):** Show tracked runs and the Model Registry.
3. **Pipeline & Orchestration:** Open `dvc.yaml` and `src/cropguard/pipelines/retrain_flow.py` (highlight `conditional_promote_task`).
4. **Monitoring & Tests:** Open `src/cropguard/monitoring/drift.py` and run `.\.venv\Scripts\python.exe -m pytest -q` in the terminal to show all tests passing.
