"""FastAPI application for CropGuard plant disease classification and Grad-CAM."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schemas import (
    HealthResponse,
    ModelMetadataResponse,
    PredictResponse,
    VisualizeResponse,
)
from backend.app.service import CropGuardInferenceService


def create_app(service: CropGuardInferenceService | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    svc = service or CropGuardInferenceService()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc.load()
        app.state.service = svc
        try:
            yield
        finally:
            svc.close()

    app = FastAPI(
        title="CropGuard API",
        description=(
            "Explainable tomato leaf disease classification with ONNX Runtime and Grad-CAM."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    cors_origins = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(
            ","
        )
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=svc.model_loaded,
            gradcam_loaded=svc.gradcam_loaded,
            model_version=svc.metadata["model_version"] if svc.metadata else None,
            runtime=svc.metadata["runtime"] if svc.metadata else "onnxruntime-cpu",
            device="cpu",
            request_count=svc.request_count,
            error_count=svc.error_count,
        )

    @app.get("/model/metadata", response_model=ModelMetadataResponse, tags=["model"])
    def model_metadata() -> ModelMetadataResponse:
        if not svc.model_loaded or svc.metadata is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model metadata is not available because no model is loaded.",
            )
        return ModelMetadataResponse(**svc.metadata)

    async def _parse_upload(file: UploadFile) -> object:
        svc.request_count += 1
        content = await file.read()
        try:
            return svc.validate_image_bytes(content)
        except OverflowError as exc:
            svc.error_count += 1
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)
            ) from exc
        except ValueError as exc:
            svc.error_count += 1
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    async def predict(file: UploadFile = File(...)) -> PredictResponse:
        if not svc.model_loaded:
            svc.error_count += 1
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not loaded.",
            )
        image = await _parse_upload(file)
        return PredictResponse(**svc.predict(image))

    @app.post("/predict/visualize", response_model=VisualizeResponse, tags=["inference"])
    async def predict_visualize(file: UploadFile = File(...)) -> VisualizeResponse:
        if not svc.model_loaded or not svc.gradcam_loaded:
            svc.error_count += 1
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model or Grad-CAM explainer is not loaded.",
            )
        image = await _parse_upload(file)
        return VisualizeResponse(**svc.visualize(image))

    return app


app = create_app()
