"""Export a PyTorch CropGuard checkpoint to ONNX, verify parity, and benchmark CPU latency."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml

from cropguard.training.datasets import IMAGENET_MEAN, IMAGENET_STD
from cropguard.training.models import build_model


def export_and_verify(
    checkpoint_path: Path,
    onnx_path: Path,
    metadata_path: Path,
    params_path: Path,
    model_version: str = "0.1.0",
    benchmark_runs: int = 30,
) -> dict[str, Any]:
    """Export checkpoint to ONNX, verify PyTorch vs ORT parity, and write metadata."""
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    export_cfg = params["export"]
    opset_version = int(export_cfg["opset_version"])
    atol = float(export_cfg["atol"])
    rtol = float(export_cfg["rtol"])

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    arch = str(ckpt["architecture"])
    class_names: list[str] = list(ckpt["class_names"])
    image_size = int(ckpt["image_size"])

    model = build_model(arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    # Verify numerical agreement on fixed deterministic sample batch
    rng = np.random.default_rng(int(params["seed"]))
    test_np = rng.standard_normal((4, 3, image_size, image_size), dtype=np.float32)
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(test_np)).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(["logits"], {"input": test_np})[0]

    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    parity_ok = bool(np.allclose(pt_logits, ort_logits, rtol=rtol, atol=atol))
    if not parity_ok:
        raise AssertionError(
            f"ONNX parity check failed: max_abs_diff={max_abs_diff:.6e} (atol={atol}, rtol={rtol})"
        )

    # Measure real CPU inference latency (batch=1)
    single_np = test_np[:1]
    for _ in range(5):
        session.run(["logits"], {"input": single_np})
    latencies_ms: list[float] = []
    for _ in range(benchmark_runs):
        t0 = time.perf_counter()
        session.run(["logits"], {"input": single_np})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))

    metadata = {
        "model_name": f"cropguard-{arch}",
        "architecture": arch,
        "model_type": str(ckpt.get("model_type", "unknown")),
        "model_version": model_version,
        "onnx_opset": opset_version,
        "runtime": "onnxruntime-cpu",
        "input_shape": [1, 3, image_size, image_size],
        "preprocessing": {
            "resize": [image_size, image_size],
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "classes": class_names,
        "num_classes": len(class_names),
        "validation_metrics": {
            "best_epoch": int(ckpt.get("best_epoch", 0)),
            "best_val_macro_f1": float(ckpt.get("best_val_macro_f1", 0.0)),
        },
        "onnx_verification": {
            "parity_passed": parity_ok,
            "max_abs_diff": max_abs_diff,
            "atol": atol,
            "rtol": rtol,
        },
        "cpu_latency_benchmark": {
            "runs": benchmark_runs,
            "mean_ms": round(mean_ms, 2),
            "p95_ms": round(p95_ms, 2),
        },
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CropGuard PyTorch checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("models/advanced_densenet121_best.pt")
    )
    parser.add_argument("--onnx-path", type=Path, default=Path("models/cropguard_model.onnx"))
    parser.add_argument(
        "--metadata-path", type=Path, default=Path("models/model_metadata.json")
    )
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--model-version", type=str, default="0.1.0")
    args = parser.parse_args()

    meta = export_and_verify(
        checkpoint_path=args.checkpoint,
        onnx_path=args.onnx_path,
        metadata_path=args.metadata_path,
        params_path=args.params,
        model_version=args.model_version,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
