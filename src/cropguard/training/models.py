"""Baseline CNN and DenseNet121 transfer-learning model definitions."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """Lightweight 4-block CNN baseline for PlantVillage classification."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_densenet121(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Build DenseNet121 with a replaced classification head."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_densenet_finetune_mode(model: nn.Module, unfreeze_top_block: bool) -> None:
    """Freeze backbone, optionally unfreezing denseblock4 + norm5 + classifier."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True
    if unfreeze_top_block:
        for name, param in model.features.named_parameters():
            if name.startswith("denseblock4") or name.startswith("norm5"):
                param.requires_grad = True


def build_model(architecture: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Factory returning the requested model architecture."""
    arch = architecture.lower()
    if arch == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)
    if arch == "densenet121":
        return build_densenet121(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported architecture: {architecture}")
