"""Phase 3 CLI: audit PlantVillage and PlantDoc, writing real CSV reports and
plots to artifacts/reports/. Rerunnable; computes everything from the actual
files on disk under data/raw/."""

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from plantcare.data.audit import (
    ImageRecord,
    class_counts,
    corrupt_files,
    exact_duplicate_groups,
    filename_stems,
    near_duplicate_groups,
    scan_class_dirs,
)

REPORTS = ROOT / "artifacts" / "reports"
DATA_RAW = ROOT / "data" / "raw"


def write_image_csv(records: list[ImageRecord], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "class", "width", "height", "mode", "format", "corrupt", "sha256"])
        for r in records:
            writer.writerow([r.path, r.cls, r.width, r.height, r.mode, r.format, r.corrupt, r.sha256])


def write_class_counts_csv(counts: dict[str, int], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "count"])
        for cls, n in sorted(counts.items()):
            writer.writerow([cls, n])


def plot_class_distribution(counts: dict[str, int], title: str, out_path: Path) -> None:
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    labels, values = zip(*items)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.3), 6))
    ax.bar(range(len(labels)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_title(title)
    ax.set_ylabel("image count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_sample_grid(records: list[ImageRecord], title: str, out_path: Path, n_classes: int = 6, n_per_class: int = 3) -> None:
    by_class: dict[str, list[ImageRecord]] = {}
    for r in records:
        if not r.corrupt:
            by_class.setdefault(r.cls, []).append(r)
    rng = random.Random(42)
    classes = rng.sample(list(by_class), min(n_classes, len(by_class)))

    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(n_per_class * 2.5, len(classes) * 2.5))
    for row, cls in enumerate(classes):
        picks = rng.sample(by_class[cls], min(n_per_class, len(by_class[cls])))
        for col in range(n_per_class):
            ax = axes[row][col] if len(classes) > 1 else axes[col]
            ax.axis("off")
            if col < len(picks):
                with Image.open(picks[col].path) as img:
                    ax.imshow(img.convert("RGB"))
            if col == 0:
                ax.set_title(cls, fontsize=7, loc="left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def audit_one(name: str, root: Path, compute_dhash: bool) -> list[ImageRecord]:
    print(f"\n=== {name}: {root} ===")
    records = scan_class_dirs(root, compute_dhash=compute_dhash)
    counts = class_counts(records)
    corrupt = corrupt_files(records)
    print(f"images: {len(records)}  classes: {len(counts)}  corrupt: {len(corrupt)}")

    safe_name = name.replace("/", "_")
    write_image_csv(records, REPORTS / f"{safe_name}_images.csv")
    write_class_counts_csv(counts, REPORTS / f"{safe_name}_class_counts.csv")
    plot_class_distribution(counts, f"{name} class distribution", REPORTS / f"{safe_name}_class_distribution.png")
    plot_sample_grid(records, f"{name} samples", REPORTS / f"{safe_name}_samples.png")

    if compute_dhash:
        exact = exact_duplicate_groups(records)
        near = near_duplicate_groups(records)
        print(f"exact-duplicate groups: {len(exact)}  near-duplicate groups: {len(near)}")
        with (REPORTS / f"{safe_name}_exact_duplicates.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sha256", "paths"])
            for h, paths in exact.items():
                writer.writerow([h, "; ".join(paths)])
        with (REPORTS / f"{safe_name}_near_duplicates.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dhash", "paths"])
            for h, paths in near.items():
                writer.writerow([h, "; ".join(paths)])

    return records


def audit_plantvillage_variant_correspondence() -> None:
    pv = DATA_RAW / "plantvillage" / "raw"
    color_stems = filename_stems(pv / "color")
    gray_stems = filename_stems(pv / "grayscale")
    seg_stems = filename_stems(pv / "segmented", suffix_to_strip="_final_masked")

    out = REPORTS / "plantvillage_variant_correspondence.csv"
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "color_count", "grayscale_count", "segmented_count", "color_eq_grayscale", "color_eq_segmented"])
        for cls in sorted(color_stems):
            c, g, s = color_stems[cls], gray_stems.get(cls, set()), seg_stems.get(cls, set())
            writer.writerow([cls, len(c), len(g), len(s), c == g, c == s])
    print(f"\nPlantVillage variant correspondence written to {out}")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)

    audit_one("plantvillage_color", DATA_RAW / "plantvillage" / "raw" / "color", compute_dhash=True)
    audit_one("plantvillage_grayscale", DATA_RAW / "plantvillage" / "raw" / "grayscale", compute_dhash=False)
    audit_one("plantvillage_segmented", DATA_RAW / "plantvillage" / "raw" / "segmented", compute_dhash=False)
    audit_plantvillage_variant_correspondence()

    audit_one("plantdoc_train", DATA_RAW / "plantdoc" / "train", compute_dhash=True)
    audit_one("plantdoc_test", DATA_RAW / "plantdoc" / "test", compute_dhash=True)

    print(f"\nAll reports written to {REPORTS}")


if __name__ == "__main__":
    main()
