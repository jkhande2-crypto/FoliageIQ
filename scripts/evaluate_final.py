"""Phase 8 CLI: final evaluation of the Phase 7-selected model.

Part A: PlantVillage held-out test split (first and only use of it).
Part B: PlantDoc cross-dataset evaluation, restricted to the 28 classes
with a reviewed mapping in configs/class_mapping.yaml. PlantDoc labels are
a separate label space — predictions are mapped through pv_to_plantdoc,
never compared by index.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from plantcare.data.class_mapping import class_to_index, index_to_class, load_mapping, pv_to_plantdoc_class
from plantcare.data.datasets import SplitImageDataset
from plantcare.data.plantdoc_dataset import PlantDocEvalDataset
from plantcare.evaluation.metrics import summarize
from plantcare.models.factory import build_model
from plantcare.training.checkpoints import load_checkpoint
from plantcare.utils.device import select_device

MANIFEST = ROOT / "data" / "splits" / "plantvillage_color_split.csv"
PLANTDOC_TEST_DIR = ROOT / "data" / "raw" / "plantdoc" / "test"
CHECKPOINT = ROOT / "artifacts" / "models" / "efficientnet_b0_best.pt"
OUT_TEST_JSON = ROOT / "artifacts" / "reports" / "final_test_evaluation.json"
OUT_PLANTDOC_JSON = ROOT / "artifacts" / "reports" / "plantdoc_cross_eval.json"

MAX_MISCLASSIFIED_SAMPLES = 25


def evaluate_plantvillage_test(model: nn.Module, device: torch.device, class_mapping: dict) -> dict:
    class_to_idx = class_to_index(class_mapping)
    idx_to_class = index_to_class(class_mapping)
    test_ds = SplitImageDataset(MANIFEST, "test", class_to_idx)
    loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    preds, labels, misclassified = [], [], []
    with torch.no_grad():
        model.eval()
        offset = 0
        for images, targets in loader:
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1)
            batch_preds = outputs.argmax(dim=1).cpu()
            for i, (pred, target) in enumerate(zip(batch_preds.tolist(), targets.tolist())):
                preds.append(pred)
                labels.append(target)
                if pred != target and len(misclassified) < MAX_MISCLASSIFIED_SAMPLES:
                    path, _ = test_ds.items[offset + i]
                    misclassified.append({
                        "path": path,
                        "true_class": idx_to_class[target],
                        "predicted_class": idx_to_class[pred],
                        "confidence": probs[i, pred].item(),
                    })
            offset += len(targets)

    summary = summarize(preds, labels, num_classes=len(class_to_idx))
    return {
        "num_images": len(labels),
        "accuracy": summary["accuracy"],
        "macro_precision": summary["macro_precision"],
        "macro_recall": summary["macro_recall"],
        "macro_f1": summary["macro_f1"],
        "per_class": {idx_to_class[i]: m for i, m in enumerate(summary["per_class"])},
        "confusion_matrix": summary["confusion_matrix"],
        "confusion_matrix_classes": [idx_to_class[i] for i in range(len(class_to_idx))],
        "misclassified_examples": misclassified,
    }


def evaluate_plantdoc(model: nn.Module, device: torch.device, class_mapping: dict) -> dict:
    pv_to_pd = pv_to_plantdoc_class(class_mapping)
    idx_to_class = index_to_class(class_mapping)
    compatible_classes = sorted(set(pv_to_pd.values()))
    class_index = {name: i for i, name in enumerate(compatible_classes)}
    unmapped_bucket = "unmapped_prediction"

    ds = PlantDocEvalDataset(PLANTDOC_TEST_DIR, set(compatible_classes))
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    preds, labels = [], []
    with torch.no_grad():
        model.eval()
        for images, true_classes, _paths in loader:
            outputs = model(images.to(device))
            batch_preds = outputs.argmax(dim=1).cpu().tolist()
            for pred_idx, true_class in zip(batch_preds, true_classes):
                predicted_pv_class = idx_to_class[pred_idx]
                predicted_plantdoc_class = pv_to_pd.get(predicted_pv_class, unmapped_bucket)
                preds.append(class_index.get(predicted_plantdoc_class, len(compatible_classes)))
                labels.append(class_index[true_class])

    # extend confusion matrix with the unmapped-prediction bucket as an extra column
    num_classes = len(compatible_classes)
    matrix = [[0] * (num_classes + 1) for _ in range(num_classes)]
    for pred, label in zip(preds, labels):
        matrix[label][pred] += 1
    correct = sum(matrix[c][c] for c in range(num_classes))
    accuracy = correct / len(labels) if labels else 0.0

    return {
        "num_images": len(labels),
        "accuracy": accuracy,
        "compatible_classes": compatible_classes,
        "excluded_plantvillage_classes": class_mapping["unmapped_plantvillage_classes"],
        "confusion_matrix": matrix,
        "confusion_matrix_classes": compatible_classes + [unmapped_bucket],
        "note": "Accuracy counted only over the 28 classes with a reviewed PlantVillage<->PlantDoc "
                 "mapping (configs/class_mapping.yaml). Predictions mapping to an excluded PlantVillage "
                 "class are scored as incorrect under 'unmapped_prediction', not dropped.",
    }


def main() -> None:
    class_mapping = load_mapping()
    device = select_device()
    print(f"Device: {device}")

    ckpt = load_checkpoint(CHECKPOINT)
    model = build_model("efficientnet_b0", num_classes=len(class_mapping["plantvillage_classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    print("Evaluating on PlantVillage test split (first use)...")
    test_result = evaluate_plantvillage_test(model, device, class_mapping)
    print(f"  accuracy={test_result['accuracy']:.4f} macro_f1={test_result['macro_f1']:.4f} "
          f"n={test_result['num_images']}")
    OUT_TEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TEST_JSON.open("w") as f:
        json.dump(test_result, f, indent=2)

    print("Evaluating cross-dataset on PlantDoc (compatible classes only)...")
    plantdoc_result = evaluate_plantdoc(model, device, class_mapping)
    print(f"  accuracy={plantdoc_result['accuracy']:.4f} n={plantdoc_result['num_images']} "
          f"compatible_classes={len(plantdoc_result['compatible_classes'])}")
    with OUT_PLANTDOC_JSON.open("w") as f:
        json.dump(plantdoc_result, f, indent=2)

    print(f"Written: {OUT_TEST_JSON}, {OUT_PLANTDOC_JSON}")


if __name__ == "__main__":
    main()
