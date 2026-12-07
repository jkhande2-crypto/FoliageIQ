"""PlantDoc test-set loader restricted to classes with a reviewed PlantVillage
mapping (configs/class_mapping.yaml). Labels are PlantDoc class name strings,
a separate label space from PlantVillage — never assume index equivalence
(CLAUDE.md §4)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from plantcare.data.transforms import eval_transform

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class PlantDocEvalDataset(Dataset):
    def __init__(self, root: Path, compatible_classes: set[str], image_size: int = 224):
        self.transform = eval_transform(image_size)
        self.items: list[tuple[Path, str]] = []
        for class_dir in sorted(Path(root).iterdir()):
            if not class_dir.is_dir() or class_dir.name not in compatible_classes:
                continue
            for path in sorted(class_dir.iterdir()):
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.items.append((path, class_dir.name))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, plantdoc_class = self.items[idx]
        with Image.open(path) as img:
            image = self.transform(img.convert("RGB"))
        return image, plantdoc_class, str(path)
