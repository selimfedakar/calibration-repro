"""Shared helpers: device selection and deterministic seeding."""

from __future__ import annotations

import random

import numpy as np
import torch


def select_device(prefer: str = "auto") -> torch.device:
    """Pick a device: cuda > mps > cpu (unless overridden)."""
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed Python/NumPy/Torch so a run is reproducible.

    CUDA/MPS-safe: the CUDA generator is only touched when CUDA is present, and
    MPS draws from the global torch RNG, so `torch.manual_seed` covers it.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
