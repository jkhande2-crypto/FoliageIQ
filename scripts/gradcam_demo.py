"""Phase 9 CLI: Grad-CAM demo on real test-split images. Shows influential
image regions per CLAUDE.md §7 - NOT proof of disease or biological cause.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from plantcare.data.class_mapping import class_to_index, index_to_class, load_mapping
from plantcare.data.transforms import IMAGE_SIZE, eval_transform
from plantcare.explainability.gradcam import GradCAM
from plantcare.models.factory import build_model
from plantcare.training.checkpoints import load_checkpoint
from plantcare.utils.device import select_device

MANIFEST = ROOT / "data" / "splits" / "plantvillage_color_split.csv"
CHECKPOINT = ROOT / "artifacts" / "models" / "efficientnet_b0_best.pt"
OUT_DIR = ROOT / "artifacts" / "reports" / "gradcam"
NUM_SAMPLES = 6


def pick_sample_paths() -> list[tuple[str, str]]:
    import csv

    with MANIFEST.open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    seen_classes: set[str] = set()
    picked = []
    for row in rows:
        if row["class"] not in seen_classes:
            seen_classes.add(row["class"])
            picked.append((row["path"], row["class"]))
        if len(picked) >= NUM_SAMPLES:
            break
    return picked


def save_overlay(image_pil: Image.Image, heatmap: np.ndarray, out_path: Path, title: str) -> None:
    colored = cm.jet(heatmap)[:, :, :3]
    base = np.asarray(image_pil.resize((IMAGE_SIZE, IMAGE_SIZE))) / 255.0
    overlay = 0.5 * base + 0.5 * colored

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(base)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title(title)
    axes[1].axis("off")
    fig.suptitle("Grad-CAM shows influential regions, not proof of disease", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    class_mapping = load_mapping()
    class_to_idx = class_to_index(class_mapping)
    idx_to_class = index_to_class(class_mapping)

    device = select_device()
    print(f"Device: {device}")

    ckpt = load_checkpoint(CHECKPOINT)
    model = build_model("efficientnet_b0", num_classes=len(class_to_idx))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    cam = GradCAM(model, model.features[-1])
    transform = eval_transform(IMAGE_SIZE)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, true_class in pick_sample_paths():
        with Image.open(path) as img:
            image_pil = img.convert("RGB")
            tensor = transform(image_pil).unsqueeze(0).to(device)

        heatmap, predicted_idx, confidence = cam.generate(tensor)
        predicted_class = idx_to_class[predicted_idx]
        correct = "correct" if predicted_class == true_class else "WRONG"

        out_path = OUT_DIR / f"{Path(path).stem}.png"
        title = f"pred={predicted_class} ({confidence:.2f}) [{correct}]"
        save_overlay(image_pil, heatmap.cpu().numpy(), out_path, title)
        print(f"{Path(path).name}: true={true_class} predicted={predicted_class} "
              f"confidence={confidence:.4f} -> {out_path.name}")

    print(f"Overlays written to {OUT_DIR}")


if __name__ == "__main__":
    main()
