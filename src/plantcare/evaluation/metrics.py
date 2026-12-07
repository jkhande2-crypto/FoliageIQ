"""Single-pass evaluation: one forward pass per model produces predictions
that every metric below is derived from (CLAUDE.md §5 "fair comparison" —
avoid redundant forward passes)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_all(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    model.to(device).eval()
    preds: list[int] = []
    labels: list[int] = []
    for images, targets in loader:
        outputs = model(images.to(device))
        preds.extend(outputs.argmax(dim=1).cpu().tolist())
        labels.extend(targets.tolist())
    return preds, labels


def confusion_matrix(preds: list[int], labels: list[int], num_classes: int) -> list[list[int]]:
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for pred, label in zip(preds, labels):
        matrix[label][pred] += 1
    return matrix


def per_class_metrics(matrix: list[list[int]]) -> list[dict[str, float]]:
    num_classes = len(matrix)
    results = []
    for c in range(num_classes):
        tp = matrix[c][c]
        fp = sum(matrix[r][c] for r in range(num_classes)) - tp
        fn = sum(matrix[c]) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        results.append({"precision": precision, "recall": recall, "f1": f1})
    return results


def summarize(preds: list[int], labels: list[int], num_classes: int) -> dict:
    matrix = confusion_matrix(preds, labels, num_classes)
    per_class = per_class_metrics(matrix)
    accuracy = sum(p == lbl for p, lbl in zip(preds, labels)) / len(labels) if labels else 0.0
    macro_precision = sum(c["precision"] for c in per_class) / num_classes
    macro_recall = sum(c["recall"] for c in per_class) / num_classes
    macro_f1 = sum(c["f1"] for c in per_class) / num_classes
    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }
