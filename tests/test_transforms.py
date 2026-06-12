"""Tests for preprocessing transforms (aspect-ratio handling)."""
from PIL import Image

from golden_berry.features.transforms import eval_transform, train_transform


def test_eval_transform_outputs_square_tensor_from_wide_image():
    t = eval_transform(size=224)(Image.new("RGB", (640, 200)))
    assert tuple(t.shape) == (3, 224, 224)


def test_eval_transform_outputs_square_tensor_from_tall_image():
    t = eval_transform(size=224)(Image.new("RGB", (200, 640)))
    assert tuple(t.shape) == (3, 224, 224)


def test_train_transform_outputs_square_tensor():
    t = train_transform(size=224)(Image.new("RGB", (300, 500)))
    assert tuple(t.shape) == (3, 224, 224)
