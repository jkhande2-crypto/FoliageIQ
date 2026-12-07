import torch

from plantcare.models.factory import build_model
from plantcare.models.transfer_learning import build_efficientnet_b0, freeze_backbone, unfreeze_all


def test_output_shape_matches_num_classes():
    model = build_efficientnet_b0(num_classes=5, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    assert model(x).shape == (2, 5)


def test_factory_builds_efficientnet_b0():
    model = build_model("efficientnet_b0", num_classes=4)
    x = torch.randn(1, 3, 224, 224)
    assert model(x).shape == (1, 4)


def test_freeze_backbone_leaves_classifier_trainable():
    model = build_efficientnet_b0(num_classes=3, pretrained=False)
    freeze_backbone(model)
    assert all(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())


def test_unfreeze_all_makes_everything_trainable():
    model = build_efficientnet_b0(num_classes=3, pretrained=False)
    freeze_backbone(model)
    unfreeze_all(model)
    assert all(p.requires_grad for p in model.parameters())


def test_pretrained_failure_raises_not_silently_random(monkeypatch):
    import plantcare.models.transfer_learning as tl

    def _boom(*args, **kwargs):
        raise OSError("simulated network failure")

    monkeypatch.setattr(tl, "efficientnet_b0", _boom)
    try:
        tl.build_efficientnet_b0(num_classes=3, pretrained=True)
        assert False, "expected RuntimeError"
    except RuntimeError as e:
        assert "pretrained" in str(e)
