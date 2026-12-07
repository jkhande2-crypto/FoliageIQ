"""PyTorch Dataset reading a split manifest CSV (path,class,split) produced
by scripts/make_splits.py. Train/eval transforms are selected by split."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from plantcare.data.transforms import eval_transform, train_transform


class SplitImageDataset(Dataset):
    def __init__(self, manifest_path: Path, split: str, class_to_idx: dict[str, int], image_size: int = 224):
        self.class_to_idx = class_to_idx
        self.transform = train_transform(image_size) if split == "train" else eval_transform(image_size)
        with Path(manifest_path).open() as f:
            rows = csv.DictReader(f)
            self.items = [(row["path"], row["class"]) for row in rows if row["split"] == split]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, cls = self.items[idx]
        with Image.open(path) as img:
            image = self.transform(img.convert("RGB"))
        return image, self.class_to_idx[cls]
