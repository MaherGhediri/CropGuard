# CropGuard — Oral Defense & Presentation Cheat Sheet

## 1. Elevator Pitch (30 Seconds)
**CropGuard** is an end-to-end **explainable plant-leaf disease classification** system for **tomatoes** (10 classes). A user uploads a leaf image through a web UI; a FastAPI backend runs **ONNX Runtime** inference on a fine-tuned **DenseNet121** model, returns class probabilities and latency, and generates a **Grad-CAM** heatmap showing which leaf regions influenced the prediction. The entire lifecycle is backed by **DVC**, **MLflow**, **Prefect**, **drift monitoring**, and **Docker Compose**.

---

## 2. Dataset & Data Hygiene
- **Source:** PlantVillage tomato leaf subset (`18,160` raw images across `10` classes: 9 diseases + 1 healthy, CC BY-SA 3.0).
- **Cleaning & Deduplication:**
  - Removed `14` exact SHA-256 duplicates.
  - Grouped `51` perceptual-hash (pHash) near-duplicates so similar images never leak across train/val/test.
  - **Final clean dataset:** `18,146` images.
- **Deterministic Splits:**
  - `Train`: `12,699` | `Val`: `2,722` | `Test`: `2,725` (kept strictly untouched until final evaluation).
- **Class Imbalance:** `14.36x` ratio between largest and smallest class → handled using **class-weighted Cross-Entropy loss** computed strictly on `Train`.

---

## 3. Model Architectures (Deep Learning Axis)
1. **Baseline — `SimpleCNN`:**
   - Custom lightweight 3-block convolutional network trained from scratch.
   - Purpose: Establishes a lower-bound benchmark to prove transfer learning adds real value.
2. **Advanced — `DenseNet121` (Transfer Learning):**
   - Pretrained on ImageNet, fine-tuned for 10 tomato classes.
   - **Why DenseNet121?** Dense connections reuse features across layers, reduce vanishing gradients, and achieve strong accuracy with fewer parameters (~8M) than heavier backbones—making CPU inference fast.
- **Training Hygiene:**
  - Training-only data augmentation (flips, rotations, color jitter).
  - Early stopping & validation-based checkpointing (`macro_f1` / `val_loss`).
  - Metrics tracked: Accuracy, Macro Precision/Recall/F1, per-class F1, confusion matrix, loss curves.

---

## 4. Explainability (Grad-CAM)
- **How it works:** Computes gradients of the predicted class score with respect to the final convolutional feature maps, producing a heatmap overlay on the leaf.
- **Key Academic Caveat:** Grad-CAM is an *explanatory visualization*, **not** proof of causal reasoning.
- **Clinical Disclaimer:** CropGuard is an educational decision-support prototype, **not** a replacement for an agronomist. PlantVillage images are lab-captured, so real-world field generalization is not guaranteed.

---

## 5. Inference & Web Application
- **ONNX Export:** Best PyTorch model exported to `models/cropguard_model.onnx` and verified for numerical parity against PyTorch (`atol`/`rtol` in `pytest`).
- **Backend (`FastAPI`):**
  - `GET /health`, `GET /model/metadata`, `POST /predict`, `POST /predict/visualize`.
  - Strict Pydantic v2 schemas, upload size/MIME/image validation, structured JSONL prediction logging (no raw images saved).
- **Frontend (`React` + `Vite`):**
  - Drag-and-drop upload, sorted probability bars, model version, latency (ms), Grad-CAM overlay, and error states.
- **Containerization (`Docker Compose`):**
  - `backend/Dockerfile` (Python 3.12 + ONNX Runtime) + `frontend/Dockerfile` (Node 20 build → Nginx) launched via `docker compose up --build`.

---

## 6. MLOps Lifecycle
- **DVC (`dvc.yaml`):** Tracks raw data, splits, and reproducible pipeline stages (`validate_split → train_baseline → train_advanced → evaluate → export_onnx`) without committing large binaries to Git.
- **MLflow:** Logs parameters, metrics, artifacts, and manages the **Model Registry** (`@production` alias).
- **Prefect (`retrain_flow.py`):** Orchestrates `validate → train → evaluate → conditional_promote`. A candidate model is only promoted if it beats accuracy & macro-F1 thresholds; otherwise the current production model is preserved.
- **Drift Monitoring (`drift.py`):** Computes **PSI** (Population Stability Index) on prediction confidence and class distribution shifts.
  - **Key Caveat:** Unlabeled prediction drift is an *operational signal*, **not** proof of accuracy degradation (true accuracy requires delayed ground-truth labels).

---

## 7. Quick Teacher Q&A Prep
- **Q: Why use ONNX Runtime instead of PyTorch in production?**
  - *A:* Lighter runtime, faster CPU inference, and decouples serving from the training framework.
- **Q: Why Macro-F1 instead of just Accuracy?**
  - *A:* Because the dataset has a `14.36x` class imbalance; Macro-F1 treats every disease class equally.
- **Q: What happens if a newly retrained model performs worse?**
  - *A:* The Prefect `conditional_promote` task rejects it and keeps the existing `@production` model in MLflow.
