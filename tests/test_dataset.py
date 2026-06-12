from pathlib import Path

import pytest
from PIL import Image

from golden_berry.data.dataset import CLASS_TO_IDX, GoldenBerryDataset


def test_class_mapping():
    assert CLASS_TO_IDX == {"unripe": 0, "ripe": 1}


def _make_fake_dataset(root: Path) -> None:
    for cls in ("ripe", "unripe"):
        (root / cls).mkdir(parents=True)
        Image.new("RGB", (32, 32), color=(255, 165, 0)).save(root / cls / "a.jpg")
        Image.new("RGB", (32, 32), color=(0, 128, 0)).save(root / cls / "b.jpg")
    (root / "test.txt").write_text("\n".join([
        "ripe/a.jpg,ripe",
        "ripe/b.jpg,ripe",
        "unripe/a.jpg,unripe",
        "unripe/b.jpg,unripe",
    ]))


def test_dataset_loads(tmp_path: Path):
    _make_fake_dataset(tmp_path)
    ds = GoldenBerryDataset(tmp_path, "test")
    assert len(ds) == 4
    img, label = ds[0]
    assert img.mode == "RGB"
    assert label in (0, 1)


def test_dataset_missing_split(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        GoldenBerryDataset(tmp_path, "nonexistent")
