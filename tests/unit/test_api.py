import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from plantcare.api.app import app, get_service
from plantcare.inference.service import InferenceService
from plantcare.models.transfer_learning import build_efficientnet_b0
from plantcare.training.checkpoints import save_checkpoint


@pytest.fixture
def client(tmp_path):
    model = build_efficientnet_b0(num_classes=3, pretrained=False)
    class_to_idx = {"healthy": 0, "blight": 1, "rust": 2}
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, "efficientnet_b0", class_to_idx, epoch=1, metrics={})
    service = InferenceService(path, architecture="efficientnet_b0")

    app.dependency_overrides[get_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def _jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 200, 30)).save(buf, format="JPEG")
    return buf.getvalue()


def test_health():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_classes(client):
    response = client.get("/classes")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    assert set(body["classes"]) == {"healthy", "blight", "rust"}


def test_predict_valid_image(client):
    response = client.post("/predict", files={"file": ("leaf.jpg", _jpeg_bytes(), "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert "top_prediction" in body
    assert len(body["top_k"]) == 3


def test_predict_rejects_wrong_content_type(client):
    response = client.post("/predict", files={"file": ("doc.txt", b"not an image", "text/plain")})
    assert response.status_code == 400


def test_predict_rejects_corrupt_image_bytes(client):
    response = client.post("/predict", files={"file": ("leaf.jpg", b"garbage-not-a-jpeg", "image/jpeg")})
    assert response.status_code == 400


def test_explain_includes_disclaimer(client):
    response = client.post("/explain", files={"file": ("leaf.jpg", _jpeg_bytes(), "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert "not proof of disease" in body["disclaimer"]
    assert body["predicted_class"] in {"healthy", "blight", "rust"}
    assert len(body["heatmap_png_base64"]) > 0
