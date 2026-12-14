"""PyTorch dataset and deterministic preprocessing/augmentation transforms."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Return training-time augmentation + normalization transforms."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Return deterministic evaluation/inference preprocessing transforms."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PlantVillageSplitDataset(Dataset):
    """Dataset backed by a deterministic split CSV (train.csv, val.csv, or test.csv)."""

    def __init__(
        self,
        csv_path: Path,
        repo_root: Path,
        transform: transforms.Compose | None = None,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        df = pd.read_csv(csv_path)
        if max_samples is not None and max_samples < len(df):
            df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        self.df = df
        self.repo_root = repo_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.repo_root / str(row["filepath"])
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb) if self.transform else transforms.ToTensor()(rgb)
        return tensor, int(row["class_id"])
