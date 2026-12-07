"""Checkpoint save/load with the metadata needed to run inference without
the training script: architecture id, class mapping, image size, and
normalization stats (CLAUDE.md §5/§9 requires this with every checkpoint)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from plantcare.data.transforms import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def save_checkpoint(
    path: Path,
    model: nn.Module,
    architecture: str,
    class_to_idx: dict[str, int],
    epoch: int,
    metrics: dict[str, Any],
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": architecture,
            "model_state": model.state_dict(),
            "class_to_idx": class_to_idx,
            "image_size": IMAGE_SIZE,
            "normalize_mean": IMAGENET_MEAN,
            "normalize_std": IMAGENET_STD,
            "epoch": epoch,
            "metrics": metrics,
            **(extra_metadata or {}),
        },
        path,
    )


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    # weights_only=False: checkpoint carries plain metadata (class map, etc.)
    # alongside tensors. Only load checkpoints this project produced itself.
    return torch.load(Path(path), map_location=map_location, weights_only=False)
