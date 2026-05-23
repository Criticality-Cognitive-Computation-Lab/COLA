"""Runtime helpers shared by comparison scripts."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve a requested device, falling back to CUDA when available."""

    if isinstance(device, torch.device):
        return device
    if device is None or str(device).strip().lower() in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device))


def detach_to_cpu(value: Any) -> Any:
    """Recursively detach tensors and move them to CPU for serialization."""

    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(detach_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [detach_to_cpu(item) for item in value]
    if isinstance(value, dict):
        return {key: detach_to_cpu(item) for key, item in value.items()}
    return value
