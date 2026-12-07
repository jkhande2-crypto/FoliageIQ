"""Matplotlib figures built from real artifacts/reports/*.json. These files
are generated, gitignored artifacts - any function here returns None if its
source file is missing, so the caller can show an honest unavailable state
rather than a fabricated number (master directive Part B §12F)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def training_curves_figure(training_log_path: Path) -> Figure | None:
    log = _load_json(training_log_path)
    if log is None:
        return None

    epochs_1 = log["stage_1_head_only"]
    epochs_2 = log["stage_2_fine_tune"]
    all_epochs = epochs_1 + epochs_2
    x = list(range(1, len(all_epochs) + 1))
    boundary = len(epochs_1)

    fig, (ax_loss, ax_acc) = plt.subplots(2, 1, figsize=(5, 5), sharex=True)
    ax_loss.plot(x, [e["train_loss"] for e in all_epochs], label="train", marker="o")
    ax_loss.plot(x, [e["val_loss"] for e in all_epochs], label="val", marker="o")
    ax_loss.axvline(boundary + 0.5, color="gray", linestyle="--", linewidth=1)
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(fontsize=8)

    ax_acc.plot(x, [e["train_accuracy"] for e in all_epochs], label="train", marker="o")
    ax_acc.plot(x, [e["val_accuracy"] for e in all_epochs], label="val", marker="o")
    ax_acc.axvline(boundary + 0.5, color="gray", linestyle="--", linewidth=1)
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_xlabel("Epoch (dashed line: frozen-head -> fine-tune)")
    ax_acc.legend(fontsize=8)

    fig.tight_layout()
    return fig


def confusion_matrix_figure(final_eval_path: Path) -> Figure | None:
    result = _load_json(final_eval_path)
    if result is None:
        return None

    matrix = np.array(result["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(matrix, cmap="Greens")
    ax.set_title("Test-set confusion matrix (38 classes)", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def per_class_precision_figure(final_eval_path: Path) -> Figure | None:
    result = _load_json(final_eval_path)
    if result is None:
        return None

    items = sorted(result["per_class"].items(), key=lambda kv: kv[1]["precision"])
    names = [k.split("___")[-1][:18] for k, _ in items]
    precisions = [v["precision"] for _, v in items]

    fig, ax = plt.subplots(figsize=(5, 8))
    ax.barh(names, precisions, color="#234E36")
    ax.set_xlabel("Precision (test split)")
    ax.set_xlim(0, 1)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    return fig
