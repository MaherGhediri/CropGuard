"""Reproducible CPU/GPU training script with MLflow tracking and early stopping."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from cropguard.training.datasets import (
    PlantVillageSplitDataset,
    get_eval_transforms,
    get_train_transforms,
)
from cropguard.training.evaluate import (
    evaluate_model,
    save_confusion_matrix_plot,
    save_loss_curves_plot,
)
from cropguard.training.models import build_model, set_densenet_finetune_mode


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_train_class_weights(train_csv: Path, num_classes: int) -> torch.Tensor:
    """Compute balanced class weights strictly from train.csv."""
    df = pd.read_csv(train_csv)
    present_classes = np.sort(df["class_id"].unique())
    weights_present = compute_class_weight(
        class_weight="balanced", classes=present_classes, y=df["class_id"].to_numpy()
    )
    full_weights = np.ones(num_classes, dtype=np.float32)
    for cls_id, w in zip(present_classes, weights_present):
        full_weights[int(cls_id)] = float(w)
    return torch.tensor(full_weights, dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch and return average loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        bs = inputs.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
    return total_loss / max(total_samples, 1)


def run_training(
    model_type: str,
    params_path: Path,
    classes_path: Path,
    repo_root: Path,
    models_dir: Path,
    reports_dir: Path,
    max_samples: int | None = None,
    epochs_override: int | None = None,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Train baseline or advanced model, log to MLflow, and save best val checkpoint."""
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    with classes_path.open("r", encoding="utf-8") as f:
        classes_cfg = yaml.safe_load(f)

    seed = int(params["seed"])
    set_seed(seed)

    class_names = [c["name"] for c in sorted(classes_cfg["classes"], key=lambda x: x["id"])]
    num_classes = len(class_names)
    image_size = int(params["data"]["image_size"])
    splits_dir = repo_root / params["data"]["splits_dir"]
    batch_size = int(params["training"]["batch_size"])

    train_ds = PlantVillageSplitDataset(
        splits_dir / "train.csv",
        repo_root=repo_root,
        transform=get_train_transforms(image_size),
        max_samples=max_samples,
        seed=seed,
    )
    val_ds = PlantVillageSplitDataset(
        splits_dir / "val.csv",
        repo_root=repo_root,
        transform=get_eval_transforms(image_size),
        max_samples=max_samples,
        seed=seed,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_type == "baseline":
        cfg = params["training"]["baseline"]
        arch = str(cfg["architecture"])
        total_epochs = epochs_override if epochs_override is not None else int(cfg["epochs"])
        freeze_epochs = 0
        lr_head = float(cfg["learning_rate"])
        lr_ft = lr_head
        patience = 3
        use_weights = bool(params["training"]["advanced"].get("use_class_weights", True))
        model = build_model(arch, num_classes=num_classes, pretrained=False).to(device)
    elif model_type == "advanced":
        cfg = params["training"]["advanced"]
        arch = str(cfg["architecture"])
        freeze_epochs = int(cfg["freeze_backbone_epochs"])
        finetune_epochs = int(cfg["finetune_epochs"])
        total_epochs = (
            epochs_override if epochs_override is not None else freeze_epochs + finetune_epochs
        )
        lr_head = float(cfg["learning_rate_head"])
        lr_ft = float(cfg["learning_rate_finetune"])
        patience = int(cfg.get("early_stopping_patience", 3))
        use_weights = bool(cfg.get("use_class_weights", True))
        model = build_model(
            arch, num_classes=num_classes, pretrained=bool(cfg.get("pretrained", True))
        ).to(device)
    else:
        raise ValueError(f"model_type must be 'baseline' or 'advanced', got: {model_type}")

    if use_weights:
        weights_tensor = compute_train_class_weights(splits_dir / "train.csv", num_classes).to(
            device
        )
        criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{model_type}_{arch}_best.pt"
    metrics_path = reports_dir / f"{model_type}_{arch}_val_metrics.json"
    cm_path = reports_dir / f"{model_type}_{arch}_val_cm.png"
    curves_path = reports_dir / f"{model_type}_{arch}_loss_curves.png"

    mlflow_uri = tracking_uri or f"sqlite:///{(repo_root / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("cropguard-tomato-disease")

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    optimizer: torch.optim.Optimizer | None = None
    current_phase = ""

    run = mlflow.start_run(run_name=f"{model_type}_{arch}")
    run_id = run.info.run_id

    with run:
        mlflow.log_params(
            {
                "model_type": model_type,
                "architecture": arch,
                "seed": seed,
                "image_size": image_size,
                "batch_size": batch_size,
                "total_epochs": total_epochs,
                "use_class_weights": use_weights,
                "max_samples": max_samples or "full",
                "device": str(device),
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
            }
        )

        for epoch in range(1, total_epochs + 1):
            if model_type == "advanced":
                want_finetune = epoch > freeze_epochs
                phase = "finetune" if want_finetune else "frozen_head"
                if phase != current_phase:
                    set_densenet_finetune_mode(model, unfreeze_top_block=want_finetune)
                    lr = lr_ft if want_finetune else lr_head
                    trainable_params = [p for p in model.parameters() if p.requires_grad]
                    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
                    current_phase = phase
            elif optimizer is None:
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=1e-4)

            t0 = time.perf_counter()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics = evaluate_model(model, val_loader, criterion, device, class_names)
            epoch_sec = time.perf_counter() - t0

            val_loss = float(val_metrics["loss"])
            val_f1 = float(val_metrics["macro_f1"])
            val_acc = float(val_metrics["accuracy"])

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": val_loss,
                    "val_macro_f1": val_f1,
                    "val_accuracy": val_acc,
                    "epoch_sec": round(epoch_sec, 2),
                }
            )
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_macro_f1": val_f1,
                    "val_accuracy": val_acc,
                    "epoch_sec": epoch_sec,
                },
                step=epoch,
            )
            print(
                f"[{model_type}:{arch}] Epoch {epoch}/{total_epochs} "
                f"({epoch_sec:.1f}s) | train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                best_val_metrics = val_metrics
                epochs_no_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "architecture": arch,
                        "model_type": model_type,
                        "num_classes": num_classes,
                        "class_names": class_names,
                        "image_size": image_size,
                        "best_val_macro_f1": best_val_f1,
                        "best_epoch": best_epoch,
                    },
                    ckpt_path,
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                    break

        save_loss_curves_plot(history, curves_path, title=f"{model_type} ({arch})")
        save_confusion_matrix_plot(
            best_val_metrics["confusion_matrix"],
            class_names,
            cm_path,
            title=f"{model_type} ({arch}) — Val CM (epoch {best_epoch})",
        )
        metrics_payload = {
            "model_type": model_type,
            "architecture": arch,
            "best_epoch": best_epoch,
            "history": history,
            "best_val_metrics": best_val_metrics,
        }
        metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

        mlflow.log_metrics(
            {
                "best_val_macro_f1": best_val_f1,
                "best_val_accuracy": float(best_val_metrics["accuracy"]),
                "best_epoch": best_epoch,
            }
        )
        mlflow.log_artifact(str(curves_path))
        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(metrics_path))
        model.eval()
        mlflow.log_artifact(str(ckpt_path), artifact_path="model")

    return {
        "checkpoint": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_accuracy": float(best_val_metrics["accuracy"]),
        "history": history,
        "run_id": run_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CropGuard baseline or advanced CNN.")
    parser.add_argument("--model", choices=["baseline", "advanced"], required=True)
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()

    result = run_training(
        model_type=args.model,
        params_path=args.params,
        classes_path=args.classes,
        repo_root=args.repo_root.resolve(),
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        max_samples=args.max_samples,
        epochs_override=args.epochs,
        tracking_uri=args.tracking_uri,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
