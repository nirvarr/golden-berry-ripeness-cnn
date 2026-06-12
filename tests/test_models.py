"""Tests for model construction and the build dispatch."""
import pytest
import torch

from golden_berry.models.architectures import NUM_CLASSES, build_model


@pytest.mark.parametrize("name", ["mobilenet_v2", "resnet50", "custom_cnn", "ResNet50"])
def test_build_model_returns_two_class_head(name: str):
    model = build_model(name, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, NUM_CLASSES)


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("not_a_model", pretrained=False)
