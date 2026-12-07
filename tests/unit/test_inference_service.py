import numpy as np
import pytest
from PIL import Image

from plantcare.inference.service import InferenceService
from plantcare.models.transfer_learning import build_efficientnet_b0
from plantcare.training.checkpoints import save_checkpoint


@pytest.fixture
def service(tmp_path):
    model = build_efficientnet_b0(num_classes=3, pretrained=False)
    class_to_idx = {"healthy": 0, "blight": 1, "rust": 2}
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path, model, "efficientnet_b0", class_to_idx, epoch=1, metrics={},
        extra_metadata={"pretrained_weights": "EfficientNet_B0_Weights.IMAGENET1K_V1"},
    )
    return InferenceService(path, architecture="efficientnet_b0")


def _dummy_image():
    return Image.new("RGB", (300, 300), color=(80, 120, 60))


def test_predict_returns_top_k_in_descending_confidence_order(service):
    result = service.predict(_dummy_image(), top_k=3)
    confidences = [item["confidence"] for item in result["top_k"]]
    assert confidences == sorted(confidences, reverse=True)
    assert result["top_prediction"] == result["top_k"][0]


def test_predict_includes_real_latency_and_metadata(service):
    result = service.predict(_dummy_image())
    assert result["preprocessing_ms"] >= 0
    assert result["inference_ms"] >= 0
    assert result["model_metadata"]["architecture"] == "efficientnet_b0"
    assert result["model_metadata"]["pretrained_weights"] == "EfficientNet_B0_Weights.IMAGENET1K_V1"


def test_class_names_ordered_by_index(service):
    assert service.class_names == ["healthy", "blight", "rust"]


def test_explain_returns_heatmap_matching_input_size(service):
    result = service.explain(_dummy_image())
    assert result["heatmap"].shape == (service.image_size, service.image_size)
    assert isinstance(result["heatmap"], np.ndarray)
    assert result["predicted_class"] in service.class_names
