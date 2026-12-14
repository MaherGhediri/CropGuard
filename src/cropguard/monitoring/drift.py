"""Input & prediction drift monitoring for CropGuard.

Note: Unlabeled prediction/confidence drift is an operational signal, NOT proof of
true accuracy degradation. Measuring true accuracy requires delayed ground-truth labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between two 1D numeric arrays."""
    if len(reference) == 0 or len(current) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    bin_edges = np.quantile(reference, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(reference), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(current), 1), eps, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_class_distribution_shift(
    ref_classes: list[str],
    cur_classes: list[str],
) -> dict[str, Any]:
    """Compare predicted class proportions between reference and current windows."""
    all_classes = sorted(set(ref_classes) | set(cur_classes))
    ref_total = max(len(ref_classes), 1)
    cur_total = max(len(cur_classes), 1)

    per_class: dict[str, dict[str, float]] = {}
    max_abs_diff = 0.0
    for cls in all_classes:
        r_pct = ref_classes.count(cls) / ref_total
        c_pct = cur_classes.count(cls) / cur_total
        diff = abs(c_pct - r_pct)
        max_abs_diff = max(max_abs_diff, diff)
        per_class[cls] = {
            "reference_pct": round(r_pct, 4),
            "current_pct": round(c_pct, 4),
            "abs_diff": round(diff, 4),
        }

    return {"max_abs_class_shift": round(max_abs_diff, 4), "per_class": per_class}


def generate_drift_report(
    reference_confidences: list[float],
    current_confidences: list[float],
    reference_classes: list[str],
    current_classes: list[str],
    psi_threshold: float = 0.2,
    class_shift_threshold: float = 0.15,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Generate a structured drift report from reference vs. current prediction logs."""
    ref_arr = np.asarray(reference_confidences, dtype=np.float64)
    cur_arr = np.asarray(current_confidences, dtype=np.float64)

    confidence_psi = compute_psi(ref_arr, cur_arr)
    class_shift = compute_class_distribution_shift(reference_classes, current_classes)

    drift_detected = bool(
        confidence_psi >= psi_threshold
        or class_shift["max_abs_class_shift"] >= class_shift_threshold
    )

    report = {
        "drift_detected": drift_detected,
        "confidence_psi": round(confidence_psi, 4),
        "psi_threshold": psi_threshold,
        "max_abs_class_shift": class_shift["max_abs_class_shift"],
        "class_shift_threshold": class_shift_threshold,
        "reference_count": len(reference_confidences),
        "current_count": len(current_confidences),
        "per_class_shift": class_shift["per_class"],
        "caveat": (
            "Unlabeled prediction/confidence drift does not prove accuracy degradation; "
            "true performance monitoring requires delayed ground-truth labels."
        ),
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report
