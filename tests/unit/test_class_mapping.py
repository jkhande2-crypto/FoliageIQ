from plantcare.data.class_mapping import class_to_index, index_to_class, load_mapping, pv_to_plantdoc_class


def test_class_to_index_deterministic():
    mapping = load_mapping()
    idx1 = class_to_index(mapping)
    idx2 = class_to_index(mapping)
    assert idx1 == idx2
    assert len(idx1) == 38
    assert idx1["Apple___Apple_scab"] == 0  # first in the sorted/declared list


def test_index_to_class_is_inverse():
    mapping = load_mapping()
    idx = class_to_index(mapping)
    rev = index_to_class(mapping)
    for cls, i in idx.items():
        assert rev[i] == cls


def test_pv_to_plantdoc_only_covers_mapped_classes():
    mapping = load_mapping()
    pv_classes = set(mapping["plantvillage_classes"])
    pd_map = pv_to_plantdoc_class(mapping)
    unmapped = set(mapping["unmapped_plantvillage_classes"])

    assert set(pd_map) | unmapped == pv_classes
    assert set(pd_map).isdisjoint(unmapped)
