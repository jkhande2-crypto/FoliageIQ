"""Leakage-safe, reproducible train/val/test split.

Images that Phase 3's audit found to be exact or near duplicates of each
other are merged into one group (union-find) so a group never crosses a
split boundary. Groups are then assigned per class to hit the target ratios
as closely as group sizes allow.
"""

from __future__ import annotations

import random
from collections import defaultdict

DEFAULT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_splits(
    items: list[tuple[str, str]],
    duplicate_groups: list[list[str]],
    ratios: dict[str, float] = DEFAULT_RATIOS,
    seed: int = 42,
) -> dict[str, str]:
    """`items`: list of (path, class). `duplicate_groups`: lists of paths that
    must stay together. Returns path -> split name ('train'/'val'/'test')."""
    paths = [p for p, _ in items]
    cls_of = dict(items)
    uf = _UnionFind(paths)
    for group in duplicate_groups:
        present = [p for p in group if p in cls_of]
        for p in present[1:]:
            uf.union(present[0], p)

    groups_by_class: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for p in paths:
        groups_by_class[cls_of[p]][uf.find(p)].append(p)

    rng = random.Random(seed)
    split_of: dict[str, str] = {}
    for cls, groups in groups_by_class.items():
        group_items = list(groups.items())
        rng.shuffle(group_items)
        total = sum(len(v) for _, v in group_items)
        targets = {name: ratio * total for name, ratio in ratios.items()}
        counts = {name: 0 for name in ratios}
        for _root, group_paths in group_items:
            deficit = {name: targets[name] - counts[name] for name in ratios}
            chosen = max(deficit, key=deficit.get)
            for p in group_paths:
                split_of[p] = chosen
            counts[chosen] += len(group_paths)

    return split_of
