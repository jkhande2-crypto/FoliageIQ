import torch
from PIL import Image

from plantcare.data.transforms import eval_transform, train_transform


def _dummy_image():
    return Image.new("RGB", (300, 200), color=(10, 20, 30))


def test_eval_transform_shape_and_determinism():
    img = _dummy_image()
    t = eval_transform(image_size=224)
    out1 = t(img)
    out2 = t(img)
    assert out1.shape == (3, 224, 224)
    assert torch.equal(out1, out2)  # no randomness


def test_train_transform_shape():
    img = _dummy_image()
    t = train_transform(image_size=224)
    out = t(img)
    assert out.shape == (3, 224, 224)
