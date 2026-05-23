"""Generic parameter snapshot helpers for comparison models."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch


DEFAULT_PARAM_NAMES = ("W_hh", "W_xh", "b_h", "W_hy", "b_y")


def extract_named_tensors(model: Any, names: Iterable[str] = DEFAULT_PARAM_NAMES) -> dict[str, np.ndarray]:
    """Extract named tensor-like attributes as detached NumPy arrays."""

    custom_extract = getattr(model, "extract_params_np", None)
    if callable(custom_extract):
        return dict(custom_extract())
    params: dict[str, np.ndarray] = {}
    for name in names:
        value = getattr(model, name)
        if torch.is_tensor(value):
            params[name] = value.detach().cpu().numpy().copy()
        else:
            params[name] = np.asarray(value, dtype=np.float32).copy()
    return params


def load_named_tensors(model: Any, params: dict[str, np.ndarray], names: Iterable[str] = DEFAULT_PARAM_NAMES) -> None:
    """Load NumPy parameter snapshots into matching model attributes."""

    custom_load = getattr(model, "load_params_np", None)
    if callable(custom_load):
        custom_load(params)
        _reset_after_load(model)
        return
    for name in names:
        value = params[name]
        current = getattr(model, name)
        if torch.is_tensor(current):
            tensor = torch.as_tensor(value, dtype=current.dtype, device=current.device)
            with torch.no_grad():
                current.copy_(tensor)
        else:
            setattr(model, name, value.copy())
    _reset_after_load(model)


def _reset_after_load(model: Any) -> None:
    if hasattr(model, "reset_state_buffers"):
        model.reset_state_buffers()
    if hasattr(model, "reset_optimizer"):
        model.reset_optimizer()
    elif hasattr(model, "optimizer") and hasattr(model.optimizer, "state"):
        model.optimizer.state.clear()
