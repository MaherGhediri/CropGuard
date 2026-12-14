"""Prefect retraining and conditional model-promotion flow for CropGuard.

Pipeline: validate -> train -> evaluate -> conditional_promote (MLflow Model Registry).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow.tracking import MlflowClient
from prefect import flow, get_run_logger, task
from prefect.exceptions import MissingContextError


def _get_logger() -> logging.Logger:
    try:
        return get_run_logger()
    except MissingContextError:
        return logging.getLogger(__name__)


def _load_params(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@task(name="validate-splits")
def validate_data_task(splits_dir: str) -> dict[str, int]:
    """Verify deterministic train/val/test split CSVs exist and are non-empty."""
    logger = _get_logger()
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        csv_path = Path(splits_dir) / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing split file: {csv_path}")
        with csv_path.open("r", encoding="utf-8") as f:
            row_count = max(sum(1 for _ in f) - 1, 0)
        if row_count == 0:
            raise ValueError(f"Split file is empty: {csv_path}")
        counts[split] = row_count
    logger.info("Validated splits: %s", counts)
    return counts


@task(name="train-candidate")
def train_candidate_task(
    config_path: str,
    model_type: str = "advanced",
    max_samples: int | None = None,
) -> dict[str, str]:
    """Run training (or smoke-test training) and return metrics path and MLflow run_id."""
    from cropguard.training.train import run_training

    logger = _get_logger()
    result = run_training(
        params_path=Path(config_path),
        classes_path=Path("configs/classes.yaml"),
        repo_root=Path("."),
        models_dir=Path("models"),
        reports_dir=Path("reports"),
        model_type=model_type,
        max_samples=max_samples,
    )
    arch = "densenet121" if model_type == "advanced" else "simple_cnn"
    metrics_path = f"reports/{model_type}_{arch}_val_metrics.json"
    logger.info("Candidate training complete. Metrics saved to %s", metrics_path)
    return {"metrics_path": metrics_path, "run_id": result["run_id"]}


@task(name="evaluate-candidate")
def evaluate_candidate_task(train_result: dict[str, str]) -> dict[str, float]:
    """Load candidate validation metrics from training result."""
    metrics_path = train_result["metrics_path"]
    with Path(metrics_path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    best = data.get("best_val_metrics", {})
    return {
        "accuracy": float(best.get("accuracy", 0.0)),
        "macro_f1": float(best.get("macro_f1", 0.0)),
        "loss": float(best.get("loss", float("inf"))),
    }


@task(name="conditional-promote")
def conditional_promote_task(
    metrics: dict[str, float],
    min_accuracy: float,
    min_macro_f1: float,
    tracking_uri: str = "sqlite:///mlflow.db",
    registered_model_name: str = "cropguard-tomato-classifier",
    run_id: str | None = None,
) -> dict[str, Any]:
    """Promote candidate in MLflow Model Registry only if it meets thresholds.

    Preserves the current Production model if the candidate fails.
    """
    logger = _get_logger()
    passed = metrics["accuracy"] >= min_accuracy and metrics["macro_f1"] >= min_macro_f1
    decision = {
        "promoted": passed,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "min_accuracy": min_accuracy,
        "min_macro_f1": min_macro_f1,
        "registered_model_name": registered_model_name,
    }

    if not passed:
        logger.warning(
            "Candidate rejected (acc=%.4f < %.4f or macro_f1=%.4f < %.4f). "
            "Preserving current production model.",
            metrics["accuracy"],
            min_accuracy,
            metrics["macro_f1"],
            min_macro_f1,
        )
        return decision

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    if run_id:
        model_uri = f"runs:/{run_id}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
        client.set_registered_model_alias(registered_model_name, "production", mv.version)
        decision["version"] = mv.version
        logger.info("Promoted %s v%s to @production", registered_model_name, mv.version)
    else:
        logger.info("Candidate passed thresholds (dry-run / no run_id provided).")

    return decision


@flow(name="cropguard-retrain-flow")
def retrain_flow(
    config_path: str = "configs/params.yaml",
    model_type: str = "advanced",
    max_samples: int | None = None,
    skip_train: bool = False,
) -> dict[str, Any]:
    """End-to-end retraining and conditional promotion flow.

    For automation, this flow can be scheduled via:
    - Prefect Cloud deployment with CronSchedule
    - Windows Task Scheduler
    - GitHub Actions schedule
    - Kubernetes CronJob
    """
    params = _load_params(Path(config_path))
    splits_dir = params.get("data", {}).get("splits_dir", "data/splits")
    promo_cfg = params.get("promotion", {})
    min_acc = float(promo_cfg.get("min_accuracy", 0.70))
    min_f1 = float(promo_cfg.get("min_macro_f1", 0.65))

    split_counts = validate_data_task(splits_dir=splits_dir)

    if skip_train:
        arch = "densenet121" if model_type == "advanced" else "simple_cnn"
        train_result = {"metrics_path": f"reports/{model_type}_{arch}_val_metrics.json", "run_id": None}
    else:
        train_result = train_candidate_task(
            config_path=config_path,
            model_type=model_type,
            max_samples=max_samples,
        )

    metrics = evaluate_candidate_task(train_result=train_result)
    decision = conditional_promote_task(
        metrics=metrics,
        min_accuracy=min_acc,
        min_macro_f1=min_f1,
        run_id=train_result["run_id"],
    )
    return {"splits": split_counts, "metrics": metrics, "decision": decision}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CropGuard Prefect retraining flow.")
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--model", default="advanced", choices=["baseline", "advanced"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    result = retrain_flow(
        config_path=args.config,
        model_type=args.model,
        max_samples=args.max_samples,
        skip_train=args.skip_train,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
