from pathlib import Path

from PIL import Image

from plantcare.data.audit import (
    class_counts,
    corrupt_files,
    exact_duplicate_groups,
    near_duplicate_groups,
    scan_class_dirs,
)


def _make_class_dirs(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    (root / "healthy").mkdir(parents=True)
    (root / "diseased").mkdir(parents=True)

    red = Image.new("RGB", (10, 10), color=(255, 0, 0))
    red.save(root / "healthy" / "a.jpg")
    red.save(root / "healthy" / "a_copy.jpg")  # exact duplicate of a.jpg

    blue = Image.new("RGB", (10, 10), color=(0, 0, 255))
    blue.save(root / "diseased" / "b.jpg")

    (root / "diseased" / "broken.jpg").write_bytes(b"not an image")
    return root


def test_scan_counts_and_corrupt(tmp_path):
    root = _make_class_dirs(tmp_path)
    records = scan_class_dirs(root, compute_dhash=True)

    counts = class_counts(records)
    assert counts["healthy"] == 2
    assert counts["diseased"] == 2

    corrupt = corrupt_files(records)
    assert len(corrupt) == 1
    assert corrupt[0].path.endswith("broken.jpg")


def test_exact_duplicates_found(tmp_path):
    root = _make_class_dirs(tmp_path)
    records = scan_class_dirs(root, compute_dhash=True)

    exact = exact_duplicate_groups(records)
    assert len(exact) == 1
    group = next(iter(exact.values()))
    assert len(group) == 2
    assert {"a.jpg", "a_copy.jpg"} == {Path(p).name for p in group}


def test_near_duplicates_include_exact(tmp_path):
    root = _make_class_dirs(tmp_path)
    records = scan_class_dirs(root, compute_dhash=True)

    near = near_duplicate_groups(records)
    assert any(len(paths) >= 2 for paths in near.values())


def test_corrupt_file_excluded_from_duplicate_groups(tmp_path):
    root = _make_class_dirs(tmp_path)
    records = scan_class_dirs(root, compute_dhash=True)

    for group in exact_duplicate_groups(records).values():
        assert not any(p.endswith("broken.jpg") for p in group)
