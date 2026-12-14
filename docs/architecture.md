# CropGuard Architecture & Technical Decisions

## 1. High-Level System Architecture

```text
+-----------------------+        HTTP/JSON + Image        +----------------------------------+
|   React Frontend      | <-----------------------------> |        FastAPI Backend           |
| (Vite + Tailwind/CSS) |                                 |  - Pydantic validation           |
+-----------------------+                                 |  - GET /health, /model/metadata  |
                                                          |  - POST /predict, /visualize     |
                                                          +--------+----------------+--------+
                                                                   |                |
                                              ONNX Runtime         |                | Grad-CAM
                                              (CPU inference)      v                v
                                                          +---------------+  +---------------+
                                                          | model.onnx    |  | PyTorch / CAM |
                                                          | + metadata    |  | visualization |
                                                          +---------------+  +---------------+
                                                                   |
                                                                   v
                                                          +----------------------------------+
                                                          | Structured Prediction Logs       |
                                                          | (JSONL: ts, version, class,      |
                                                          |  confidence, latency, image stats)|
                                                          +----------------+-----------------+
                                                                           |
                                                                           v
                                                          +----------------------------------+
                                                          | Drift & Monitoring Report        |
                                                          | (Input brightness/size/stats +   |
                                                          |  class & confidence distribution)|
                                                          +----------------------------------+

Offline / MLOps Lifecycle:
  DVC (data + splits + models)  <--->  Prefect Flow (validate -> prep -> train -> eval -> promote)
                                                  |
                                                  v
                                        MLflow (Experiments + Model Registry)
```

---

## 2. Key Technical Trade-Offs (For Academic Defense)

1. **Prefect vs. Apache Airflow:**
   - **Choice:** **Prefect** (Python-native functions decorated with `@flow` and `@task`).
   - **Why:** Airflow requires multiple heavy services (scheduler, webserver, metadata DB, executor), which adds unnecessary operational overhead for a single student on a laptop. Prefect runs lightweight Python flows locally with clear execution graphs and logs, while demonstrating full orchestration concepts.

2. **Model Family (Baseline vs. Advanced Transfer Learning):**
   - **Baseline:** Lightweight custom CNN (or frozen `MobileNetV3-Small` / `ResNet18` feature extractor) to establish a clean lower bound on the fixed splits.
   - **Advanced Candidate:** `EfficientNetV2-S` or `DenseNet121` (from the teacher-recommended families). Final selection will be finalized in Stage 2 based on CPU/Colab training time and parameter count (`DenseNet121` ~8M params or `EfficientNet-B0`/`EfficientNetV2-S` ~5–21M params).
   - **Why:** Both offer strong accuracy-per-FLOP on leaf textures without requiring massive Vision Transformer compute.

3. **ONNX Runtime Inference + Grad-CAM:**
   - **Prediction (`POST /predict`):** Served via **ONNX Runtime** on CPU for deterministic, framework-decoupled, fast inference.
   - **Explainability (`POST /predict/visualize`):** Grad-CAM requires gradients with respect to the last convolutional feature map, which ONNX inference graphs strip out. We will compute Grad-CAM cleanly from the matching PyTorch model checkpoint (or export an auxiliary feature-map ONNX output if desired, though PyTorch hook-based Grad-CAM on the exact validated checkpoint is standard, transparent, and easy to defend).

4. **CPU-Only Laptop vs. Hosted GPU Training:**
   - **Local Machine Finding:** No NVIDIA GPU available; local Python is 3.15.2; Docker & Compose are installed.
   - **Strategy:** Keep all training code in `src/cropguard/training/` driven by `configs/params.yaml`.
     - If local CPU training is fast enough for our chosen lightweight model/subset, we run it locally.
     - If full fine-tuning is too slow on CPU, we can run the exact repo scripts in a free Google Colab/Kaggle GPU session and pull back the trained weights/MLflow artifacts—while keeping **100% of inference, API, UI, tests, and MLOps pipelines runnable on local CPU**.
   - **Python Version Compatibility:** Since Python 3.15.2 is very new, ML libraries (`torch`, `onnxruntime`, `mlflow`, `dvc`, `prefect`) may lack prebuilt Windows wheels for 3.15. Using Docker (`python:3.11-slim` or `3.12-slim`) or installing Python 3.11/3.12 locally ensures reliable dependency installation.

5. **Monitoring & Drift vs. True Performance:**
   - Unlabeled production predictions can detect **input drift** (e.g., brightness, contrast, blur, resolution shifts) and **prediction drift** (class distribution or confidence shifts), **not** true accuracy drop.
   - True accuracy monitoring requires delayed ground-truth labels / agronomist feedback.

---

## 3. Dataset Acquisition & Leakage Prevention Plan (Stage 1)

- **Candidate Dataset:** PlantVillage tomato leaf subset (expected ~10 classes; exact count, class names, and license will be verified directly from the downloaded source in Stage 1).
- **Acquisition Options:** Official Kaggle / Hugging Face / Mendeley / GitHub mirror with documented URL, download date, and license.
- **Validation & Leakage Guards:**
  1. Verify every file opens cleanly as RGB image (`PIL.Image.verify()`).
  2. Compute exact hashes (SHA-256) and perceptual hashes (pHash / dHash) to detect exact or near-duplicate images **before** splitting so duplicates never leak across train/val/test.
  3. Create deterministic **stratified** train / validation / test splits (e.g., 70% / 15% / 15%) using a fixed random seed, saved as CSV manifests tracked by DVC.
  4. Compute normalization stats / class weights strictly on the **train** split only.
