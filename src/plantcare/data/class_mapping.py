"""Load the deterministic PlantVillage class->index map and the reviewed
PlantVillage<->PlantDoc class mapping from configs/class_mapping.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "class_mapping.yaml"


def load_mapping(path: Path = DEFAULT_PATH) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def class_to_index(mapping: dict) -> dict[str, int]:
    return {cls: i for i, cls in enumerate(mapping["plantvillage_classes"])}


def index_to_class(mapping: dict) -> dict[int, str]:
    return {i: cls for cls, i in class_to_index(mapping).items()}


def pv_to_plantdoc_class(mapping: dict) -> dict[str, str]:
    """PlantVillage class -> PlantDoc class name, compatible classes only."""
    return {pv: entry["plantdoc_class"] for pv, entry in mapping["pv_to_plantdoc"].items()}
