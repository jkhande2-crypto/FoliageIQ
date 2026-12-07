from plantcare.data.class_mapping import load_mapping
from plantcare.guidance.disease_guidance import GUIDANCE, get_guidance


def test_every_plantvillage_class_has_guidance():
    mapping = load_mapping()
    classes = set(mapping["plantvillage_classes"])
    assert set(GUIDANCE.keys()) == classes


def test_disease_entries_never_invent_dosages():
    for entry in GUIDANCE.values():
        for field in ("immediate_actions", "prevention", "field_hygiene"):
            for item in entry.get(field, []):
                assert "mg" not in item.lower() and "ppm" not in item.lower()


def test_get_guidance_returns_matching_crop():
    guidance = get_guidance("Tomato___Late_blight")
    assert guidance["crop"] == "Tomato"
    assert guidance["status"] == "disease"


def test_get_guidance_unavailable_for_unknown_class():
    guidance = get_guidance("Unknown___class")
    assert guidance["status"] == "unavailable"
