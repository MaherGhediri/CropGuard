"""Evaluation metrics, confusion matrix plotting, and checkpoint evaluation CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from cropguard.training.datasets import PlantVillageSplitDataset, get_eval_transforms
from cropguard.training.models import build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    """Evaluate a PyTorch model on a DataLoader and return full metrics."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = inputs.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = outputs.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(all_targets, all_preds, labels=labels_idx)
    per_class = classification_report(
        all_targets,
        all_preds,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "loss": round(avg_loss, 6),
        "accuracy": round(acc, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "num_samples": total_samples,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def save_confusion_matrix_plot(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    """Save a readable confusion matrix heatmap PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    short_names = [name.replace("Tomato___", "") for name in class_names]
    ax.set(
        xticks=np.arange(len(short_names)),
        yticks=np.arange(len(short_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                format(cm_arr[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_loss_curves_plot(
    history: list[dict[str, float]],
    out_path: Path,
    title: str = "Training & Validation Curves",
) -> None:
    """Save train/val loss and validation macro-F1 curves PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["val_macro_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, train_loss, label="Train Loss", marker="o")
    ax1.plot(epochs, val_loss, label="Val Loss", marker="s")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_f1, label="Val Macro F1", color="green", marker="^")
    ax2.set_title(f"{title} — Val Macro F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro F1")
    ax2.set_ylim(0.0, 1.05)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved CropGuard checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-cm", type=Path, default=None)
    args = parser.parse_args()

    with args.params.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    class_names: list[str] = ckpt["class_names"]
    image_size = int(ckpt["image_size"])
    arch = str(ckpt["architecture"])

    model = build_model(arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    device = torch.device("cpu")
    model.to(device)

    splits_dir = args.repo_root / params["data"]["splits_dir"]
    dataset = PlantVillageSplitDataset(
        csv_path=splits_dir / f"{args.split}.csv",
        repo_root=args.repo_root,
        transform=get_eval_transforms(image_size),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(params["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    metrics = evaluate_model(model, loader, nn.CrossEntropyLoss(), device, class_names)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.out_cm:
        save_confusion_matrix_plot(
            metrics["confusion_matrix"],
            class_names,
            args.out_cm,
            title=f"{arch} ({args.split})",
        )

    summary = {k: v for k, v in metrics.items() if k not in {"confusion_matrix", "per_class"}}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
