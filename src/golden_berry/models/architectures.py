"""Three architectures for ripeness binary classification."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

NUM_CLASSES = 2


def _mobilenet_v2(pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    m = models.mobilenet_v2(weights=weights)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    return m


def _resnet50(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    m = models.resnet50(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m


class CustomCNN(nn.Module):
    """Lightweight 4-block CNN — sanity baseline / edge-deployable."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name == "mobilenet_v2":
        return _mobilenet_v2(pretrained)
    if name == "resnet50":
        return _resnet50(pretrained)
    if name == "custom_cnn":
        return CustomCNN()
    raise ValueError(f"Unknown model: {name}")
