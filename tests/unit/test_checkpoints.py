import torch

from plantcare.models.custom_cnn import CustomCNN
from plantcare.training.checkpoints import load_checkpoint, save_checkpoint


def test_checkpoint_round_trip(tmp_path):
    model = CustomCNN(num_classes=3)
    class_to_idx = {"healthy": 0, "a": 1, "b": 2}
    path = tmp_path / "ckpt.pt"

    save_checkpoint(path, model, "custom_cnn", class_to_idx, epoch=1, metrics={"val_loss": 0.5})
    ckpt = load_checkpoint(path)

    assert ckpt["architecture"] == "custom_cnn"
    assert ckpt["class_to_idx"] == class_to_idx
    assert ckpt["epoch"] == 1
    assert "image_size" in ckpt and "normalize_mean" in ckpt and "normalize_std" in ckpt

    reloaded = CustomCNN(num_classes=3)
    reloaded.load_state_dict(ckpt["model_state"])
    x = torch.randn(1, 3, 224, 224)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x))
