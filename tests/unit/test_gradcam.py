import torch

from plantcare.explainability.gradcam import GradCAM
from plantcare.models.transfer_learning import build_efficientnet_b0


def test_gradcam_produces_valid_heatmap():
    model = build_efficientnet_b0(num_classes=3, pretrained=False)
    model.eval()
    cam = GradCAM(model, model.features[-1])

    image = torch.randn(1, 3, 224, 224)
    heatmap, predicted_class, confidence = cam.generate(image)

    assert heatmap.shape == (224, 224)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert predicted_class in (0, 1, 2)
    assert 0.0 <= confidence <= 1.0


def test_gradcam_respects_explicit_target_class():
    model = build_efficientnet_b0(num_classes=3, pretrained=False)
    model.eval()
    cam = GradCAM(model, model.features[-1])

    image = torch.randn(1, 3, 224, 224)
    _heatmap, predicted_class, _confidence = cam.generate(image, target_class=1)

    assert predicted_class == 1
