import torch
from torch.utils.data import DataLoader, TensorDataset

from plantcare.models.custom_cnn import CustomCNN
from plantcare.training.engine import evaluate, fit, train_one_epoch


def _tiny_loader(n=8, num_classes=2):
    x = torch.randn(n, 3, 32, 32)
    y = torch.randint(0, num_classes, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=4)


def test_train_one_epoch_reduces_or_tracks_loss():
    model = CustomCNN(num_classes=2)
    loader = _tiny_loader()
    device = torch.device("cpu")
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    metrics = train_one_epoch(model, loader, device, criterion, optimizer)
    assert metrics.total == 8
    assert metrics.avg_loss >= 0


def test_evaluate_does_not_update_weights():
    model = CustomCNN(num_classes=2)
    loader = _tiny_loader()
    device = torch.device("cpu")
    criterion = torch.nn.CrossEntropyLoss()

    before = [p.clone() for p in model.parameters()]
    evaluate(model, loader, device, criterion)
    after = list(model.parameters())
    assert all(torch.equal(b, a) for b, a in zip(before, after))


def test_fit_saves_checkpoint_and_returns_history(tmp_path):
    model = CustomCNN(num_classes=2)
    train_loader = _tiny_loader()
    val_loader = _tiny_loader()
    ckpt_path = tmp_path / "ckpt.pt"

    history, best_val_loss = fit(
        model,
        train_loader,
        val_loader,
        torch.device("cpu"),
        architecture="custom_cnn",
        class_to_idx={"a": 0, "b": 1},
        checkpoint_path=ckpt_path,
        epochs=2,
    )
    assert len(history) == 2
    assert ckpt_path.exists()
    assert best_val_loss < float("inf")
