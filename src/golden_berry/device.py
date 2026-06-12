"""Device selection and synchronization helpers shared across train/eval/inference."""
from __future__ import annotations

import torch


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Block until all queued work on ``device`` has finished.

    Required before reading a wall-clock timer: both CUDA and MPS dispatch
    kernels asynchronously, so without this the timer measures enqueue time,
    not compute time.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
