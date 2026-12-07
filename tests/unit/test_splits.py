from plantcare.data.splits import assign_splits


def test_duplicate_group_never_crosses_split():
    items = [(f"c1_{i}.jpg", "healthy") for i in range(20)] + [(f"c2_{i}.jpg", "diseased") for i in range(20)]
    dup_groups = [["c1_0.jpg", "c1_1.jpg", "c1_2.jpg"]]

    split_of = assign_splits(items, dup_groups, seed=0)

    splits_in_group = {split_of[p] for p in dup_groups[0]}
    assert len(splits_in_group) == 1


def test_ratios_approximately_respected():
    items = [(f"img_{i}.jpg", "cls") for i in range(1000)]
    split_of = assign_splits(items, duplicate_groups=[], seed=1)

    counts = {"train": 0, "val": 0, "test": 0}
    for s in split_of.values():
        counts[s] += 1

    assert 650 <= counts["train"] <= 750
    assert 100 <= counts["val"] <= 200
    assert 100 <= counts["test"] <= 200


def test_deterministic_given_same_seed():
    items = [(f"img_{i}.jpg", "cls") for i in range(200)]
    s1 = assign_splits(items, [], seed=7)
    s2 = assign_splits(items, [], seed=7)
    assert s1 == s2


def test_every_item_assigned_exactly_once():
    items = [(f"img_{i}.jpg", "a" if i % 2 else "b") for i in range(50)]
    split_of = assign_splits(items, [], seed=3)
    assert set(split_of) == {p for p, _ in items}
    assert all(s in {"train", "val", "test"} for s in split_of.values())
