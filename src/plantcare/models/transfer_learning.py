"""EfficientNet-B0 transfer learning: replace the ImageNet head with one
sized for our classes, and freeze/unfreeze the backbone for two-stage
training (frozen-head warmup, then fine-tune)."""

import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

PRETRAINED_WEIGHTS_ID = "EfficientNet_B0_Weights.IMAGENET1K_V1"


def build_efficientnet_b0(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        model = efficientnet_b0(weights=weights)
    except Exception as exc:
        if pretrained:
            raise RuntimeError(
                f"Failed to load pretrained EfficientNet-B0 weights ({PRETRAINED_WEIGHTS_ID}): {exc}. "
                "Not falling back to random init while claiming 'pretrained' - fix connectivity/cache and retry."
            ) from exc
        raise

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True
