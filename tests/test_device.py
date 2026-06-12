"""Tests for the shared device helpers."""
import torch

from golden_berry.device import select_device, synchronize


def test_select_device_returns_a_valid_backend():
    assert select_device().type in {"cuda", "mps", "cpu"}


def test_synchronize_is_a_safe_noop_on_cpu():
    # Must never raise regardless of backend; CPU has nothing to sync.
    synchronize(torch.device("cpu"))
    synchronize(select_device())
