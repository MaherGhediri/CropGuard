# Requirements Traceability Matrix — CropGuard

This matrix maps all requirements from the **Advanced Deep Learning** and **MLOps** courses (as specified in the *CropGuard — Devin AI Project Brief*) to project components, priority (`Must-Have` vs. `Stretch Goal` for a solo student), and current status.

---

## 1. Advanced Deep Learning (Axis 1: CNN + Transfer Learning / Fine-Tuning)

| ID | Requirement | Priority | Target Stage | Status | Notes |
|---|---|---|---|---|---|
| DL-01 | Verified public dataset (PlantVillage tomato subset): exact classes, counts, license, integrity check | Must-Have | Stage 1 | Done | 18,160 raw -> 18,146 clean across 10 classes (CC BY-SA 3.0) |
| DL-02 | Deterministic stratified train/val/test splits with fixed seed & duplicate/leakage check | Must-Have | Stage 1 | Done | 14 exact dups removed; 51 near-dup groups kept together |
| DL-03 | Simple, documented baseline CNN (e.g., small CNN or frozen pretrained backbone) | Must-Have | Stage 2 | Planned | Same splits & protocol as advanced model |
| DL-04 | Advanced transfer-learning CNN (EfficientNetV2 or DenseNet family) with selective fine-tuning | Must-Have | Stage 2 | Planned | Architecture chosen for CPU/Colab feasibility |
| DL-05 | Preprocessing consistency & training-time data augmentation | Must-Have | Stage 1–2 | Planned | Fit stats/weights on train split only |
| DL-06 | Justified class-imbalance handling (e.g., class-weighted CrossEntropy if imbalanced) | Must-Have | Stage 1–2 | Planned | Decide after inspecting train class counts |
| DL-07 | Rigorous evaluation: accuracy, macro P/R/F1, per-class metrics, confusion matrix, loss curves | Must-Have | Stage 2 | Planned | Best checkpoint selected on validation metric |
| DL-08 | Early stopping & validation checkpointing | Must-Have | Stage 2 | Planned | Prevent overfitting |
| DL-09 | Grad-CAM explainability integrated into backend endpoint and frontend UI | Must-Have | Stage 2, 4, 5 | Planned | Includes clear disclaimer on limitations |
| DL-10 | Export approved model to ONNX & verify numerical parity with PyTorch | Must-Have | Stage 3 | Planned | Fixed tolerance check in tests |
| DL-11 | Inference latency benchmark on stated hardware/runtime | Must-Have | Stage 3 | Planned | Real measured CPU latency |
| DL-12 | FP16 / INT8 quantization | Stretch Goal | Stage 3+ | Deferred | Optional; document if CPU/time permits |

---

## 2. MLOps Course Requirements

| ID | Requirement | Priority | Target Stage | Status | Notes |
|---|---|---|---|---|---|
| ML-01 | Professional Git repo structure, README, configs, tests, documentation | Must-Have | Stage 0 | Done | Initialized in Stage 0 |
| ML-02 | Data & artifact versioning with DVC (no large binaries in Git) | Must-Have | Stage 1, 6 | In Progress | Data tracked in Stage 1; models/dvc.yaml in Stage 6 |
| ML-03 | Reproducible pipeline via `params.yaml` and `dvc.yaml` | Must-Have | Stage 6 | Planned | Preprocess → Train → Evaluate → Export |
| ML-04 | MLflow experiment tracking (params, metrics, plots, artifacts) & Model Registry | Must-Have | Stage 2, 6 | Planned | Track model version & dataset version |
| ML-05 | FastAPI inference service (`/health`, `/model/metadata`, `/predict`, `/predict/visualize`) | Must-Have | Stage 4 | Planned | Strict Pydantic schemas & Swagger `/docs` |
| ML-06 | Safe upload validation (size/type limits, no client filename trust or path exposure) | Must-Have | Stage 4 | Planned | Verified via negative API tests |
| ML-07 | React frontend (drag-and-drop upload, probabilities, metadata, latency, Grad-CAM, error states) | Must-Have | Stage 5 | Planned | Preloaded examples if license allows |
| ML-08 | Webcam capture / continuous inference in UI | Stretch Goal | Stage 5+ | Deferred | Only after core upload UI is stable |
| ML-09 | Workflow orchestration with Prefect (preferred over Airflow for solo scope) | Must-Have | Stage 6 | Planned | Data val → prep → train → eval → promote |
| ML-10 | Guarded candidate model promotion (explicit thresholds; keep prod model on failure) | Must-Have | Stage 6 | Planned | Never auto-replace without passing gates |
| ML-11 | Structured prediction logging (timestamp, version, class, confidence, latency; no raw uploads) | Must-Have | Stage 4, 6 | Planned | Privacy-safe metadata logs |
| ML-12 | Input/prediction drift monitoring report (distinct from ground-truth accuracy) | Must-Have | Stage 6 | Planned | Evidently or lightweight statistical checks |
| ML-13 | Operational metrics (request count, error count, latency) | Must-Have | Stage 4, 6 | Planned | Exposed via logs / `/metrics` or report |
| ML-14 | Automated retraining trigger & Prometheus/Grafana dashboards | Stretch Goal | Stage 6+ | Deferred | Document trigger workflow; dashboards optional |
| ML-15 | Unit & API integration tests (`pytest`) runnable offline without full dataset or GPU | Must-Have | Stage 1–6 | Planned | Synthetic fixtures/mocks for CI |
| ML-16 | Dockerfiles (multi-stage frontend) & `docker-compose.yml` one-command startup | Must-Have | Stage 7 | Planned | Local multi-service orchestration |
| ML-17 | GitHub Actions CI (lint/format, unit/API tests, Docker build checks) | Must-Have | Stage 7 | Planned | Automated on push / PR |
| ML-18 | Cloud deployment | Stretch Goal | — | Deferred | Local Docker Compose is primary target |
