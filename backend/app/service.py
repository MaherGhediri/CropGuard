"""Inference service wrapping ONNX Runtime, PyTorch Grad-CAM, and structured logging."""

from __future__ import annotations

import base64
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, UnidentifiedImageError

from cropguard.inference.gradcam import (
    GradCAM,
    get_target_conv_layer,
    overlay_heatmap_on_image,
)
from cropguard.training.datasets import get_eval_transforms
from cropguard.training.models import build_model

ACADEMIC_DISCLAIMER = (
    "CropGuard is an educational decision-support prototype trained on controlled PlantVillage "
    "tomato leaf images. It does not replace a professional agronomist or guarantee field accuracy."
)
GRADCAM_EXPLANATION = (
    "Grad-CAM highlights image regions that most influenced the CNN's predicted class score. "
    "It is an explanatory visualization, not proof that the model reasons causally."
)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over 1D logits."""
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


class CropGuardInferenceService:
    """Manages model loading, safe image validation, prediction, Grad-CAM, and JSONL logs."""

    def __init__(
        self,
        onnx_path: Path | None = None,
        torch_ckpt_path: Path | None = None,
        metadata_path: Path | None = None,
        prediction_log_path: Path | None = None,
        max_upload_mb: int | None = None,
    ) -> None:
        self.onnx_path = onnx_path or Path(
            os.getenv("ONNX_MODEL_PATH", "models/cropguard_model.onnx")
        )
        self.torch_ckpt_path = torch_ckpt_path or Path(
            os.getenv("TORCH_CHECKPOINT_PATH", "models/advanced_densenet121_best.pt")
        )
        self.metadata_path = metadata_path or Path(
            os.getenv("MODEL_METADATA_PATH", "models/model_metadata.json")
        )
        self.prediction_log_path = prediction_log_path or Path(
            os.getenv("PREDICTION_LOG_PATH", "logs/predictions.jsonl")
        )
        self.max_upload_bytes = (
            (max_upload_mb if max_upload_mb is not None else int(os.getenv("MAX_UPLOAD_MB", "10")))
            * 1024
            * 1024
        )

        self.session: ort.InferenceSession | None = None
        self.metadata: dict[str, Any] | None = None
        self.torch_model: torch.nn.Module | None = None
        self.gradcam: GradCAM | None = None
        self.transform = None
        self.request_count = 0
        self.error_count = 0

    @property
    def model_loaded(self) -> bool:
        return self.session is not None and self.metadata is not None

    @property
    def gradcam_loaded(self) -> bool:
        return self.gradcam is not None

    def load(self) -> None:
        """Load ONNX model, metadata, and optional PyTorch checkpoint for Grad-CAM."""
        if self.onnx_path.exists() and self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.session = ort.InferenceSession(
                str(self.onnx_path), providers=["CPUExecutionProvider"]
            )
            image_size = int(self.metadata["input_shape"][2])
            self.transform = get_eval_transforms(image_size)

        if self.torch_ckpt_path.exists():
            ckpt = torch.load(self.torch_ckpt_path, map_location="cpu", weights_only=True)
            arch = str(ckpt["architecture"])
            num_classes = int(ckpt["num_classes"])
            model = build_model(arch, num_classes=num_classes, pretrained=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.torch_model = model
            target_layer = get_target_conv_layer(model, arch)
            self.gradcam = GradCAM(model, target_layer)

    def close(self) -> None:
        if self.gradcam is not None:
            self.gradcam.close()
            self.gradcam = None

    def validate_image_bytes(self, content: bytes) -> Image.Image:
        """Validate upload size and decode safely into an RGB PIL Image."""
        if not content:
            raise ValueError("Uploaded file is empty.")
        if len(content) > self.max_upload_bytes:
            raise OverflowError(
                f"File exceeds maximum allowed size of {self.max_upload_bytes // (1024 * 1024)} MB."
            )
        try:
            with Image.open(io.BytesIO(content)) as img:
                img.verify()
            with Image.open(io.BytesIO(content)) as img:
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Uploaded file is not a valid image.") from exc

    def _log_prediction(
        self,
        image: Image.Image,
        predicted_class: str,
        confidence: float,
        latency_ms: float,
    ) -> None:
        """Append non-sensitive prediction metadata to JSONL log (no raw image stored)."""
        self.prediction_log_path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(image, dtype=np.float32) / 255.0
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_version": self.metadata["model_version"] if self.metadata else "unknown",
            "predicted_class": predicted_class,
            "confidence": round(confidence, 6),
            "latency_ms": round(latency_ms, 2),
            "image_width": image.width,
            "image_height": image.height,
            "mean_brightness": round(float(arr.mean()), 4),
        }
        with self.prediction_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Run ONNX Runtime inference on a validated RGB PIL image."""
        if not self.model_loaded or self.session is None or self.metadata is None:
            raise RuntimeError("Model is not loaded.")

        t0 = time.perf_counter()
        tensor = self.transform(image).unsqueeze(0).numpy().astype(np.float32)
        logits = self.session.run(["logits"], {"input": tensor})[0][0]
        probs = softmax(logits)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        classes: list[str] = self.metadata["classes"]
        pred_idx = int(np.argmax(probs))
        predicted_class = classes[pred_idx]
        confidence = float(probs[pred_idx])

        prob_list = sorted(
            [
                {"class_name": cls_name, "probability": round(float(p), 6)}
                for cls_name, p in zip(classes, probs)
            ],
            key=lambda x: x["probability"],
            reverse=True,
        )

        self._log_prediction(image, predicted_class, confidence, latency_ms)
        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 6),
            "probabilities": prob_list,
            "model_version": str(self.metadata["model_version"]),
            "latency_ms": round(latency_ms, 2),
            "disclaimer": ACADEMIC_DISCLAIMER,
        }

    def visualize(self, image: Image.Image) -> dict[str, Any]:
        """Run prediction and generate a base64-encoded Grad-CAM overlay PNG."""
        pred_result = self.predict(image)
        if self.gradcam is None or self.metadata is None:
            raise RuntimeError("Grad-CAM model is not loaded.")

        t0 = time.perf_counter()
        tensor = self.transform(image).unsqueeze(0)
        classes: list[str] = self.metadata["classes"]
        target_idx = classes.index(pred_result["predicted_class"])
        heatmap, _, _ = self.gradcam.generate(tensor, class_idx=target_idx)
        overlay = overlay_heatmap_on_image(image, heatmap)

        buf = io.BytesIO()
        overlay.save(buf, format="PNG")
        b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
        total_latency = pred_result["latency_ms"] + (time.perf_counter() - t0) * 1000.0

        return {
            **pred_result,
            "latency_ms": round(total_latency, 2),
            "gradcam_image_base64": f"data:image/png;base64,{b64_str}",
            "gradcam_explanation": GRADCAM_EXPLANATION,
        }
