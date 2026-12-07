"""Phase 5 CLI: train the custom CNN on the PlantVillage color split.

--smoke: tiny subset (2 classes, 20 images each), 1 epoch, CPU-safe check
that the pipeline round-trips (train -> checkpoint -> reload -> predict).
Without --smoke: real training on the full split manifest.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.utils.data import DataLoader, Subset

from plantcare.data.class_mapping import class_to_index, load_mapping
from plantcare.data.datasets import SplitImageDataset
from plantcare.models.factory import build_model
from plantcare.training.checkpoints import load_checkpoint
from plantcare.training.engine import fit
from plantcare.utils.device import select_device

MANIFEST = ROOT / "data" / "splits" / "plantvillage_color_split.csv"
CHECKPOINT = ROOT / "artifacts" / "models" / "custom_cnn_best.pt"
LOG_PATH = ROOT / "artifacts" / "reports" / "custom_cnn_training_log.json"


def smoke_subset_indices(dataset: SplitImageDataset, n_classes: int = 2, n_per_class: int = 20) -> list[int]:
    by_class: dict[str, list[int]] = {}
    for i, (_path, cls) in enumerate(dataset.items):
        by_class.setdefault(cls, []).append(i)
        if len(by_class) >= n_classes and all(len(v) >= n_per_class for v in by_class.values()):
            break
    chosen_classes = list(by_class)[:n_classes]
    indices = []
    for cls in chosen_classes:
        indices.extend(by_class[cls][:n_per_class])
    return indices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    class_mapping = load_mapping()
    class_to_idx = class_to_index(class_mapping)
    num_classes = len(class_to_idx)

    device = select_device() if not args.smoke else torch.device("cpu")
    print(f"Device: {device}  Smoke mode: {args.smoke}")

    train_ds = SplitImageDataset(MANIFEST, "train", class_to_idx)
    val_ds = SplitImageDataset(MANIFEST, "val", class_to_idx)

    if args.smoke:
        train_ds = Subset(train_ds, smoke_subset_indices(train_ds))
        val_ds = Subset(val_ds, smoke_subset_indices(val_ds, n_per_class=5))
        epochs, batch_size, checkpoint_path = 1, 4, ROOT / "artifacts" / "models" / "smoke_cnn.pt"
    else:
        epochs, batch_size, checkpoint_path = args.epochs, args.batch_size, CHECKPOINT

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model("custom_cnn", num_classes=num_classes)

    start = time.time()
    history, _best_val_loss = fit(
        model,
        train_loader,
        val_loader,
        device,
        architecture="custom_cnn",
        class_to_idx=class_to_idx,
        checkpoint_path=checkpoint_path,
        epochs=epochs,
    )
    elapsed = time.time() - start
    print(json.dumps(history, indent=2))
    print(f"Elapsed: {elapsed:.1f}s")

    if args.smoke:
        ckpt = load_checkpoint(checkpoint_path)
        reloaded = build_model("custom_cnn", num_classes=num_classes)
        reloaded.load_state_dict(ckpt["model_state"])
        reloaded.eval()
        sample_image, _ = train_ds[0]
        with torch.no_grad():
            out1 = model.cpu().eval()(sample_image.unsqueeze(0))
            out2 = reloaded(sample_image.unsqueeze(0))
        assert torch.allclose(out1, out2), "reloaded checkpoint prediction mismatch"
        print("Smoke test OK: checkpoint round-trip prediction matches.")
    else:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("w") as f:
            json.dump({"architecture": "custom_cnn", "elapsed_seconds": elapsed, "history": history}, f, indent=2)
        print(f"Training log written to {LOG_PATH}")


if __name__ == "__main__":
    main()
