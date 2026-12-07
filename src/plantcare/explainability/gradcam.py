"""Grad-CAM: highlights which image regions most influenced a prediction.

This shows influence, not proof of disease or biological causation
(CLAUDE.md §7) - treat the heatmap as a debugging aid, not a diagnosis.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def generate(self, image: torch.Tensor, target_class: int | None = None) -> tuple[torch.Tensor, int, float]:
        """`image`: (1, C, H, W). Returns (heatmap (H, W) in [0, 1], predicted/target class idx, confidence)."""
        self.model.zero_grad()
        output = self.model(image)
        probs = torch.softmax(output, dim=1)
        if target_class is None:
            target_class = int(output.argmax(dim=1).item())
        confidence = probs[0, target_class].item()

        output[0, target_class].backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze()
        cam_min, cam_max = cam.min(), cam.max()
        heatmap = (cam - cam_min) / (cam_max - cam_min) if cam_max > cam_min else torch.zeros_like(cam)
        return heatmap, target_class, confidence
