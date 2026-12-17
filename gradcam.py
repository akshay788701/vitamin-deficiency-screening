"""Grad-CAM explainability heatmap for visualizing salient conjunctival regions."""

from __future__ import annotations

import cv2
import numpy as np
import torch


class GradCAM:
    """Compute Grad-CAM attribution maps for a specified convolutional layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Return normalized [0, 1] 2D Grad-CAM map for the target class index."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        score = logits[:, class_idx].sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)[0, 0].cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32)


def overlay_gradcam(
    image_rgb: np.ndarray,
    cam_map: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB uint8 image."""
    h, w, _ = image_rgb.shape
    cam_resized = cv2.resize(cam_map, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_bgr = cv2.applyColorMap(
        np.uint8(np.clip(cam_resized * 255.0, 0, 255)), cv2.COLORMAP_TURBO
    )
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(
        np.float32
    )
    return np.clip(blended, 0, 255).astype(np.uint8)
