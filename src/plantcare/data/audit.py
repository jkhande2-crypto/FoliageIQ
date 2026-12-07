"""Reusable dataset audit: scan class-labeled image directories and report
counts, corrupt files, dimensions, and exact/near duplicates from the actual
files on disk (never from published summary figures)."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


@dataclass
class ImageRecord:
    path: str
    cls: str
    width: int | None
    height: int | None
    mode: str | None
    format: str | None
    corrupt: bool
    sha256: str | None
    dhash: str | None


def dhash(img: Image.Image, hash_size: int = 8) -> str:
    """64-bit difference hash: cheap, rotation/scale-sensitive but good enough
    to flag near-identical images (e.g. re-saved or lightly cropped copies)."""
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    pixels = list(small.getdata())
    bits = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits.append(pixels[offset + col] > pixels[offset + col + 1])
    return "".join("1" if b else "0" for b in bits)


def inspect_image(path: Path, cls: str, compute_dhash: bool) -> ImageRecord:
    sha = None
    try:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        pass

    width = height = mode = fmt = dh = None
    corrupt = False
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
            mode, fmt = img.mode, img.format
            if compute_dhash:
                dh = dhash(img)
    except Exception:
        corrupt = True

    return ImageRecord(str(path), cls, width, height, mode, fmt, corrupt, sha, dh)


def scan_class_dirs(root: Path, compute_dhash: bool = False) -> list[ImageRecord]:
    """`root` must contain one subdirectory per class, images inside each."""
    records = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(class_dir.rglob("*")):
            if f.is_file() and f.suffix in IMAGE_EXTENSIONS:
                records.append(inspect_image(f, class_dir.name, compute_dhash))
    return records


def class_counts(records: list[ImageRecord]) -> Counter:
    return Counter(r.cls for r in records)


def corrupt_files(records: list[ImageRecord]) -> list[ImageRecord]:
    return [r for r in records if r.corrupt]


def exact_duplicate_groups(records: list[ImageRecord]) -> dict[str, list[str]]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r.sha256 and not r.corrupt:
            by_hash[r.sha256].append(r.path)
    return {h: paths for h, paths in by_hash.items() if len(paths) > 1}


def near_duplicate_groups(records: list[ImageRecord]) -> dict[str, list[str]]:
    by_dhash: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r.dhash and not r.corrupt:
            by_dhash[r.dhash].append(r.path)
    return {h: paths for h, paths in by_dhash.items() if len(paths) > 1}


def filename_stems(root: Path, suffix_to_strip: str = "") -> dict[str, set[str]]:
    """Per-class set of filename stems, with an optional known suffix stripped,
    for cheap cross-variant correspondence checks (no re-hashing needed when
    variants are known to share deterministic filenames)."""
    result: dict[str, set[str]] = {}
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        stems = set()
        for f in class_dir.rglob("*"):
            if f.is_file() and f.suffix in IMAGE_EXTENSIONS:
                stem = f.stem
                if suffix_to_strip and stem.endswith(suffix_to_strip):
                    stem = stem[: -len(suffix_to_strip)]
                stems.add(stem)
        result[class_dir.name] = stems
    return result
