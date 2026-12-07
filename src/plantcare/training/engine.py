"""Shared train/eval loop, reused by both the custom CNN and (Phase 6) the
transfer-learning model so training logic is written once."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from plantcare.training.checkpoints import save_checkpoint
from plantcare.training.metrics import EpochMetrics


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> EpochMetrics:
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()
    metrics = EpochMetrics()

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train_mode:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if train_mode:
                loss.backward()
                optimizer.step()
            correct = (logits.argmax(1) == labels).sum().item()
            metrics.update(loss.item(), correct, images.size(0))
    return metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> EpochMetrics:
    return _run_epoch(model, loader, device, criterion, optimizer)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> EpochMetrics:
    return _run_epoch(model, loader, device, criterion, optimizer=None)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    architecture: str,
    class_to_idx: dict[str, int],
    checkpoint_path: Path,
    epochs: int = 10,
    lr: float = 1e-3,
    patience: int = 3,
    initial_best_val_loss: float = float("inf"),
    extra_metadata: dict | None = None,
) -> tuple[list[dict], float]:
    """Trains with early stopping on val loss; saves the best checkpoint.

    `initial_best_val_loss` lets a later training stage (e.g. fine-tuning
    after a frozen-backbone warmup) avoid overwriting a better checkpoint
    from an earlier stage with a worse early epoch of its own.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    history = []
    best_val_loss = initial_best_val_loss
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, device, criterion, optimizer)
        val_metrics = evaluate(model, val_loader, device, criterion)

        record = {
            "epoch": epoch,
            "train_loss": train_metrics.avg_loss,
            "train_accuracy": train_metrics.accuracy,
            "val_loss": val_metrics.avg_loss,
            "val_accuracy": val_metrics.accuracy,
        }
        history.append(record)

        if val_metrics.avg_loss < best_val_loss:
            best_val_loss = val_metrics.avg_loss
            epochs_without_improvement = 0
            save_checkpoint(checkpoint_path, model, architecture, class_to_idx, epoch, record, extra_metadata)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    return history, best_val_loss
