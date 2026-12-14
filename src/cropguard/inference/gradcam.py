"""Grad-CAM explainability visualization for SimpleCNN and DenseNet121."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


def get_target_conv_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Return the final convolutional layer/block for Grad-CAM."""
    arch = architecture.lower()
    if arch == "simple_cnn":
        # Last Conv2d in SimpleCNN.features (index 12)
        return model.features[12]
    if arch == "densenet121":
        return model.features.norm5
    raise ValueError(f"Unsupported architecture for Grad-CAM: {architecture}")


class GradCAM:
    """Compute Grad-CAM heatmaps for a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(
        self, _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        self._activations = output.detach()
        output.register_hook(self._save_tensor_gradient)

    def _save_tensor_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def close(self) -> None:
        """Remove registered PyTorch hooks."""
        self._fwd_handle.remove()

    def generate(
        self, input_tensor: torch.Tensor, class_idx: int | None = None
    ) -> tuple[np.ndarray, int, torch.Tensor]:
        """Return (heatmap_01 [H, W], predicted_or_target_class_idx, logits)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[0, class_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        # Global average pooling of gradients over spatial dimensions
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), class_idx, logits.detach()


def overlay_heatmap_on_image(
    original_rgb: Image.Image, heatmap: np.ndarray, alpha: float = 0.45
) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB PIL image."""
    h, w = heatmap.shape
    resized = original_rgb.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    base_arr = np.asarray(resized, dtype=np.float32) / 255.0

    cmap = colormaps["jet"]
    colored_heatmap = cmap(heatmap)[..., :3].astype(np.float32)

    blended = (1.0 - alpha) * base_arr + alpha * colored_heatmap
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")
