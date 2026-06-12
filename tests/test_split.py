"""Tests for the stratified train/val/test split."""
from collections import Counter
from pathlib import Path

from PIL import Image

from golden_berry.data.split import make_splits


def _populate(src: Path, n_ripe: int, n_unripe: int) -> None:
    for cls, n in (("ripe", n_ripe), ("unripe", n_unripe)):
        (src / cls).mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (8, 8)).save(src / cls / f"{i}.jpg")


def _read(src: Path, name: str) -> list[str]:
    return [ln for ln in (src / f"{name}.txt").read_text().splitlines() if ln.strip()]


def test_split_partitions_every_image_exactly_once(tmp_path: Path):
    _populate(tmp_path, n_ripe=100, n_unripe=40)
    make_splits(tmp_path, train=0.70, val=0.15, seed=42)

    rels = [ln.split(",")[0] for name in ("train", "val", "test") for ln in _read(tmp_path, name)]
    assert len(rels) == 140  # nothing lost
    assert len(set(rels)) == 140  # nothing duplicated across splits


def test_split_ratios_are_stratified_per_class(tmp_path: Path):
    _populate(tmp_path, n_ripe=100, n_unripe=40)
    make_splits(tmp_path, train=0.70, val=0.15, seed=42)

    for name, expected in (("train", {"ripe": 70, "unripe": 28}),
                           ("val", {"ripe": 15, "unripe": 6})):
        counts = Counter(ln.split(",")[1] for ln in _read(tmp_path, name))
        assert counts == Counter(expected)
    # test gets the remainder
    test_counts = Counter(ln.split(",")[1] for ln in _read(tmp_path, "test"))
    assert test_counts == Counter({"ripe": 15, "unripe": 6})


def test_split_is_deterministic_for_a_seed(tmp_path: Path):
    _populate(tmp_path, n_ripe=30, n_unripe=20)
    make_splits(tmp_path, seed=7)
    first = _read(tmp_path, "train")
    make_splits(tmp_path, seed=7)
    assert _read(tmp_path, "train") == first
