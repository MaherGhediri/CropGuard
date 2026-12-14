"""Offline FastAPI integration tests using synthetic images and temp ONNX models."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import create_app
from backend.app.service import CropGuardInferenceService
from cropguard.inference.export_onnx import export_and_verify
from cropguard.training.models import build_model


def _make_png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    arr = np.full((size[1], size[0], 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_test_service(tmp_path: Path, max_upload_mb: int = 1) -> CropGuardInferenceService:
    model = build_model("simple_cnn", num_classes=3, pretrained=False)
    ckpt_path = tmp_path / "model.pt"
    onnx_path = tmp_path / "model.onnx"
    meta_path = tmp_path / "metadata.json"
    params_path = tmp_path / "params.yaml"
    log_path = tmp_path / "predictions.jsonl"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": "simple_cnn",
            "model_type": "baseline",
            "num_classes": 3,
            "class_names": ["Tomato___A", "Tomato___B", "Tomato___healthy"],
            "image_size": 224,
            "best_val_macro_f1": 0.75,
            "best_epoch": 1,
        },
        ckpt_path,
    )
    params_path.write_text(
        yaml.safe_dump({"seed": 42, "export": {"opset_version": 17, "atol": 1e-4, "rtol": 1e-3}}),
        encoding="utf-8",
    )
    export_and_verify(
        checkpoint_path=ckpt_path,
        onnx_path=onnx_path,
        metadata_path=meta_path,
        params_path=params_path,
        benchmark_runs=2,
    )
    return CropGuardInferenceService(
        onnx_path=onnx_path,
        torch_ckpt_path=ckpt_path,
        metadata_path=meta_path,
        prediction_log_path=log_path,
        max_upload_mb=max_upload_mb,
    )


def test_model_not_loaded_returns_503(tmp_path: Path) -> None:
    svc = CropGuardInferenceService(
        onnx_path=tmp_path / "missing.onnx",
        torch_ckpt_path=tmp_path / "missing.pt",
        metadata_path=tmp_path / "missing.json",
    )
    with TestClient(create_app(svc)) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is False

        assert client.get("/model/metadata").status_code == 503
        r_pred = client.post(
            "/predict", files={"file": ("leaf.png", _make_png_bytes(), "image/png")}
        )
        assert r_pred.status_code == 503


def test_predict_and_visualize_endpoints(tmp_path: Path) -> None:
    svc = _build_test_service(tmp_path)
    with TestClient(create_app(svc)) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is True
        assert r_health.json()["gradcam_loaded"] is True

        r_meta = client.get("/model/metadata")
        assert r_meta.status_code == 200
        assert r_meta.json()["num_classes"] == 3

        png_bytes = _make_png_bytes()
        r_pred = client.post("/predict", files={"file": ("leaf.png", png_bytes, "image/png")})
        assert r_pred.status_code == 200
        body = r_pred.json()
        assert body["predicted_class"] in {"Tomato___A", "Tomato___B", "Tomato___healthy"}
        assert len(body["probabilities"]) == 3
        assert body["latency_ms"] >= 0.0

        r_vis = client.post(
            "/predict/visualize", files={"file": ("leaf.png", png_bytes, "image/png")}
        )
        assert r_vis.status_code == 200
        vis_body = r_vis.json()
        assert vis_body["gradcam_image_base64"].startswith("data:image/png;base64,")
        assert "Grad-CAM" in vis_body["gradcam_explanation"]

        # Verify structured JSONL log was written without storing image bytes
        lines = svc.prediction_log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        log_entry = json.loads(lines[0])
        assert "predicted_class" in log_entry
        assert "latency_ms" in log_entry


def test_invalid_and_oversized_uploads(tmp_path: Path) -> None:
    svc = _build_test_service(tmp_path, max_upload_mb=1)
    with TestClient(create_app(svc)) as client:
        r_bad = client.post("/predict", files={"file": ("bad.txt", b"not-an-image", "text/plain")})
        assert r_bad.status_code == 400

        oversized = b"x" * (1024 * 1024 + 10)
        r_big = client.post("/predict", files={"file": ("big.png", oversized, "image/png")})
        assert r_big.status_code == 413
