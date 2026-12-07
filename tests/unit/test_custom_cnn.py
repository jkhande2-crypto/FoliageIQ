import torch

from plantcare.models.custom_cnn import CustomCNN
from plantcare.models.factory import build_model


def test_output_shape_matches_num_classes():
    model = CustomCNN(num_classes=5)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 5)


def test_factory_builds_custom_cnn():
    model = build_model("custom_cnn", num_classes=7)
    x = torch.randn(1, 3, 224, 224)
    assert model(x).shape == (1, 7)


def test_factory_rejects_unknown_architecture():
    try:
        build_model("not_a_real_model", num_classes=3)
        assert False, "expected ValueError"
    except ValueError:
        pass
