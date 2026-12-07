"""Name -> model constructor registry, so training/inference/API code picks
a model by a string architecture id instead of importing each class."""

import torch.nn as nn

from plantcare.models.custom_cnn import CustomCNN

_REGISTRY = {
    "custom_cnn": CustomCNN,
}


def build_model(architecture: str, num_classes: int) -> nn.Module:
    if architecture not in _REGISTRY:
        raise ValueError(f"Unknown architecture '{architecture}'. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[architecture](num_classes=num_classes)
