"""Single-image inference helpers used by the Streamlit app and the CLI."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from golden_berry.device import select_device, synchronize
from golden_berry.features.transforms import eval_transform
from golden_berry.models.architectures import build_model

CLASS_NAMES = ["unripe", "ripe"]

__all__ = ["CLASS_NAMES", "Prediction", "load_model", "predict", "select_device"]


@dataclass
class Prediction:
    label: str
    prob_ripe: float
    prob_unripe: float
    confidence: float
    latency_ms: float

    @property
    def probs(self) -> dict[str, float]:
        return {"unripe": self.prob_unripe, "ripe": self.prob_ripe}


def load_model(arch: str, weights: Path, device: torch.device) -> torch.nn.Module:
    model = build_model(arch, pretrained=False).to(device)
    state = torch.load(weights, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def predict(model: torch.nn.Module, image: Image.Image, device: torch.device) -> Prediction:
    tensor = eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        # warmup-free; single call is fine for UI latency display
        t0 = time.perf_counter()
        logits = model(tensor)
        synchronize(device)
        latency_ms = (time.perf_counter() - t0) * 1000
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    pred_idx = int(probs[1] >= probs[0])
    return Prediction(
        label=CLASS_NAMES[pred_idx],
        prob_unripe=float(probs[0]),
        prob_ripe=float(probs[1]),
        confidence=float(max(probs)),
        latency_ms=float(latency_ms),
    )
