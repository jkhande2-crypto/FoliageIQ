"""Phase 4 CLI: build the leakage-safe PlantVillage color split manifest.

Reads Phase 3's already-generated audit CSVs (artifacts/reports/) instead of
re-scanning/re-hashing 54k images. Run scripts/audit_dataset.py first if
those reports don't exist yet.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from plantcare.data.splits import DEFAULT_RATIOS, assign_splits

REPORTS = ROOT / "artifacts" / "reports"
SPLITS_DIR = ROOT / "data" / "splits"
SEED = 42


def load_items(csv_path: Path) -> list[tuple[str, str]]:
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        return [(row["path"], row["class"]) for row in reader if row["corrupt"] == "False"]


def load_duplicate_groups(csv_path: Path) -> list[list[str]]:
    with csv_path.open() as f:
        reader = csv.reader(f)
        next(reader)
        return [row[1].split("; ") for row in reader]


def main() -> None:
    items = load_items(REPORTS / "plantvillage_color_images.csv")
    dup_groups = load_duplicate_groups(REPORTS / "plantvillage_color_exact_duplicates.csv")
    dup_groups += load_duplicate_groups(REPORTS / "plantvillage_color_near_duplicates.csv")

    split_of = assign_splits(items, dup_groups, ratios=DEFAULT_RATIOS, seed=SEED)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SPLITS_DIR / "plantvillage_color_split.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "class", "split"])
        for path, cls in items:
            writer.writerow([path, cls, split_of[path]])

    counts = {"train": 0, "val": 0, "test": 0}
    for s in split_of.values():
        counts[s] += 1

    summary = {
        "seed": SEED,
        "ratios": DEFAULT_RATIOS,
        "total_images": len(items),
        "duplicate_groups_respected": len(dup_groups),
        "split_counts": counts,
    }
    with (SPLITS_DIR / "plantvillage_color_split_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
