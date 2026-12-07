"""Shared inference service: one model load, used by both the FastAPI app
(Phase 11) and the Streamlit app (Phase 12) so preprocessing and model
loading are never duplicated (CLAUDE.md §8)."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image

from plantcare.data.transforms import eval_transform
from plantcare.explainability.gradcam import GradCAM
from plantcare.models.factory import build_model
from plantcare.training.checkpoints import load_checkpoint
from plantcare.utils.device import select_device


class InferenceService:
    def __init__(self, checkpoint_path: Path, architecture: str = "efficientnet_b0"):
        self.architecture = architecture
        checkpoint = load_checkpoint(checkpoint_path)
        self.class_to_idx: dict[str, int] = checkpoint["class_to_idx"]
        self.idx_to_class: dict[int, str] = {i: cls for cls, i in self.class_to_idx.items()}
        self.pretrained_weights = checkpoint.get("pretrained_weights")
        self.image_size: int = checkpoint["image_size"]

        self.device = select_device()
        self.model = build_model(architecture, num_classes=len(self.class_to_idx))
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device).eval()

        self.transform = eval_transform(
            self.image_size, checkpoint["normalize_mean"], checkpoint["normalize_std"]
        )
        self._gradcam = GradCAM(self.model, self.model.features[-1])

    @property
    def class_names(self) -> list[str]:
        return [self.idx_to_class[i] for i in range(len(self.idx_to_class))]

    def predict(self, image: Image.Image, top_k: int = 3) -> dict:
        t0 = time.time()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        t1 = time.time()
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0]
        t2 = time.time()

        top_probs, top_idx = probs.topk(min(top_k, len(self.idx_to_class)))
        top_k_results = [
            {"class": self.idx_to_class[idx.item()], "confidence": prob.item()}
            for prob, idx in zip(top_probs, top_idx)
        ]
        return {
            "top_prediction": top_k_results[0],
            "top_k": top_k_results,
            "preprocessing_ms": (t1 - t0) * 1000,
            "inference_ms": (t2 - t1) * 1000,
            "model_metadata": {
                "architecture": self.architecture,
                "pretrained_weights": self.pretrained_weights,
                "image_size": self.image_size,
                "device": str(self.device),
            },
        }

    def explain(self, image: Image.Image) -> dict:
        """EfficientNet-B0-only (the served architecture) - not a generic
        multi-architecture explainer."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        heatmap, predicted_idx, confidence = self._gradcam.generate(tensor)
        return {
            "heatmap": heatmap.cpu().numpy(),
            "predicted_class": self.idx_to_class[predicted_idx],
            "confidence": confidence,
        }
