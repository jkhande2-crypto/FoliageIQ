"""Phase 6 CLI: two-stage EfficientNet-B0 transfer learning on the same
PlantVillage color split as scripts/train.py (fair comparison, Phase 7).

Stage 1: freeze the pretrained backbone, train only the replaced classifier
head. Stage 2: unfreeze everything, fine-tune at a lower learning rate,
continuing from stage 1's weights (not from scratch).

--smoke: tiny CPU subset, 1 epoch each stage, verifies the pipeline.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.utils.data import DataLoader

from plantcare.data.class_mapping import class_to_index, load_mapping
from plantcare.data.datasets import SplitImageDataset
from plantcare.models.factory import build_model
from plantcare.models.transfer_learning import PRETRAINED_WEIGHTS_ID, freeze_backbone, unfreeze_all
from plantcare.training.checkpoints import load_checkpoint
from plantcare.training.engine import fit
from plantcare.utils.device import select_device

MANIFEST = ROOT / "data" / "splits" / "plantvillage_color_split.csv"
CHECKPOINT = ROOT / "artifacts" / "models" / "efficientnet_b0_best.pt"
LOG_PATH = ROOT / "artifacts" / "reports" / "efficientnet_b0_training_log.json"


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
    parser.add_argument("--head-epochs", type=int, default=2)
    parser.add_argument("--finetune-epochs", type=int, default=2)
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
        from torch.utils.data import Subset

        train_ds = Subset(train_ds, smoke_subset_indices(train_ds))
        val_ds = Subset(val_ds, smoke_subset_indices(val_ds, n_per_class=5))
        head_epochs, finetune_epochs, batch_size = 1, 1, 4
        checkpoint_path = ROOT / "artifacts" / "models" / "smoke_efficientnet_b0.pt"
    else:
        head_epochs, finetune_epochs, batch_size = args.head_epochs, args.finetune_epochs, args.batch_size
        checkpoint_path = CHECKPOINT

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model("efficientnet_b0", num_classes=num_classes)

    start = time.time()

    freeze_backbone(model)
    history_head, best_val_loss = fit(
        model, train_loader, val_loader, device,
        architecture="efficientnet_b0", class_to_idx=class_to_idx,
        checkpoint_path=checkpoint_path, epochs=head_epochs, lr=1e-3,
        extra_metadata={"pretrained_weights": PRETRAINED_WEIGHTS_ID, "stage": "head_only_frozen_backbone"},
    )

    unfreeze_all(model)
    history_finetune, best_val_loss = fit(
        model, train_loader, val_loader, device,
        architecture="efficientnet_b0", class_to_idx=class_to_idx,
        checkpoint_path=checkpoint_path, epochs=finetune_epochs, lr=1e-4,
        initial_best_val_loss=best_val_loss,
        extra_metadata={"pretrained_weights": PRETRAINED_WEIGHTS_ID, "stage": "fine_tune_all_layers"},
    )

    elapsed = time.time() - start
    full_history = {"stage_1_head_only": history_head, "stage_2_fine_tune": history_finetune}
    print(json.dumps(full_history, indent=2))
    print(f"Elapsed: {elapsed:.1f}s  Best val loss: {best_val_loss:.4f}")

    if args.smoke:
        ckpt = load_checkpoint(checkpoint_path)
        reloaded = build_model("efficientnet_b0", num_classes=num_classes)
        reloaded.load_state_dict(ckpt["model_state"])
        reloaded.eval()
        sample_image, _ = train_ds[0]
        with torch.no_grad():
            out1 = model.cpu().eval()(sample_image.unsqueeze(0))
            out2 = reloaded(sample_image.unsqueeze(0))
        assert torch.allclose(out1, out2, atol=1e-5), "reloaded checkpoint prediction mismatch"
        print("Smoke test OK: checkpoint round-trip prediction matches.")
    else:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("w") as f:
            json.dump(
                {"architecture": "efficientnet_b0", "elapsed_seconds": elapsed, **full_history},
                f, indent=2,
            )
        print(f"Training log written to {LOG_PATH}")


if __name__ == "__main__":
    main()
