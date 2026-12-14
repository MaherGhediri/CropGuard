"""Strict Pydantic v2 schemas for CropGuard FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool
    gradcam_loaded: bool
    model_version: str | None = None
    runtime: str
    device: str
    request_count: int = 0
    error_count: int = 0


class ModelMetadataResponse(BaseModel):
    model_name: str
    architecture: str
    model_version: str
    runtime: str
    input_shape: list[int]
    preprocessing: dict[str, Any]
    classes: list[str]
    num_classes: int
    validation_metrics: dict[str, Any]


class ClassProbability(BaseModel):
    class_name: str
    probability: float = Field(..., ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    predicted_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: list[ClassProbability]
    model_version: str
    latency_ms: float = Field(..., ge=0.0)
    disclaimer: str


class VisualizeResponse(PredictResponse):
    gradcam_image_base64: str
    gradcam_explanation: str
