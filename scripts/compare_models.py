"""Phase 7 CLI: fair comparison of custom_cnn vs efficientnet_b0 on the
validation split (test is reserved for Phase 8). One forward pass per
model; all metrics derive from those predictions.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from plantcare.data.class_mapping import class_to_index, index_to_class, load_mapping
from plantcare.data.datasets import SplitImageDataset
from plantcare.evaluation.metrics import predict_all, summarize
from plantcare.models.factory import build_model
from plantcare.training.checkpoints import load_checkpoint
from plantcare.utils.device import select_device

MANIFEST = ROOT / "data" / "splits" / "plantvillage_color_split.csv"
CHECKPOINTS = {
    "custom_cnn": ROOT / "artifacts" / "models" / "custom_cnn_best.pt",
    "efficientnet_b0": ROOT / "artifacts" / "models" / "efficientnet_b0_best.pt",
}
OUT_JSON = ROOT / "artifacts" / "reports" / "model_comparison.json"
OUT_DOC = ROOT / "docs" / "model_comparison.md"


def measure_inference_latency(
    model: nn.Module, sample_image: torch.Tensor, device: torch.device, n: int = 30
) -> float:
    model.eval()
    x = sample_image.unsqueeze(0).to(device)
    with torch.no_grad():
        model(x)  # warmup, excluded from timing
        start = time.time()
        for _ in range(n):
            model(x)
        elapsed = time.time() - start
    return elapsed / n


def main() -> None:
    class_mapping = load_mapping()
    class_to_idx = class_to_index(class_mapping)
    idx_to_class = index_to_class(class_mapping)
    num_classes = len(class_to_idx)

    device = select_device()
    print(f"Device: {device}")

    val_ds = SplitImageDataset(MANIFEST, "val", class_to_idx)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    sample_image, _ = val_ds[0]

    results = {}
    for architecture, ckpt_path in CHECKPOINTS.items():
        ckpt = load_checkpoint(ckpt_path)
        model = build_model(architecture, num_classes=num_classes)
        model.load_state_dict(ckpt["model_state"])

        preds, labels = predict_all(model, val_loader, device)
        summary = summarize(preds, labels, num_classes)
        latency = measure_inference_latency(model, sample_image, device)

        results[architecture] = {
            "accuracy": summary["accuracy"],
            "macro_precision": summary["macro_precision"],
            "macro_recall": summary["macro_recall"],
            "macro_f1": summary["macro_f1"],
            "per_class": {idx_to_class[i]: m for i, m in enumerate(summary["per_class"])},
            "confusion_matrix": summary["confusion_matrix"],
            "checkpoint_size_bytes": ckpt_path.stat().st_size,
            "inference_latency_seconds": latency,
            "device": str(device),
        }
        print(f"{architecture}: accuracy={summary['accuracy']:.4f} macro_f1={summary['macro_f1']:.4f} "
              f"latency={latency * 1000:.2f}ms size={ckpt_path.stat().st_size / 1e6:.2f}MB")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Raw results written to {OUT_JSON}")


if __name__ == "__main__":
    main()
