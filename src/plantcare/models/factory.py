"""Name -> model constructor registry, so training/inference/API code picks
a model by a string architecture id instead of importing each class."""

import torch.nn as nn

from plantcare.models.custom_cnn import CustomCNN
from plantcare.models.transfer_learning import build_efficientnet_b0

_REGISTRY = {
    "custom_cnn": lambda num_classes: CustomCNN(num_classes=num_classes),
    "efficientnet_b0": lambda num_classes: build_efficientnet_b0(num_classes=num_classes),
}


def build_model(architecture: str, num_classes: int) -> nn.Module:
    if architecture not in _REGISTRY:
        raise ValueError(f"Unknown architecture '{architecture}'. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[architecture](num_classes=num_classes)
