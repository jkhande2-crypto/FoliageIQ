from PIL import Image

from plantcare.data.plantdoc_dataset import PlantDocEvalDataset


def _make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32)).save(path)


def test_only_compatible_classes_are_loaded(tmp_path):
    _make_image(tmp_path / "Apple leaf" / "a.jpg")
    _make_image(tmp_path / "Soyabean leaf" / "b.jpg")
    _make_image(tmp_path / "Unmapped weird leaf" / "c.jpg")

    ds = PlantDocEvalDataset(tmp_path, compatible_classes={"Apple leaf", "Soyabean leaf"})

    assert len(ds) == 2
    labels = {label for _path, label in ds.items}
    assert labels == {"Apple leaf", "Soyabean leaf"}


def test_getitem_returns_tensor_label_and_path(tmp_path):
    _make_image(tmp_path / "Apple leaf" / "a.jpg")
    ds = PlantDocEvalDataset(tmp_path, compatible_classes={"Apple leaf"})

    image, label, path = ds[0]
    assert image.shape == (3, 224, 224)
    assert label == "Apple leaf"
    assert path.endswith("a.jpg")
