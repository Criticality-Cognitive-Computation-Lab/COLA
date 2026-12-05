"""Runtime helpers shared by comparison scripts."""

from __future__ import annotations

import os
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


def set_global_seed(seed: int, deterministic_cudnn: bool = True) -> None:
    """Seed all RNGs and optionally configure deterministic cuDNN kernels."""
    seed_everything(seed)
    if deterministic_cudnn and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def configure_runtime_backend(args: Any | None = None) -> str:
    """Resolve the runtime option and apply TF32 settings when requested."""
    runtime_opt = "none"
    if args is not None:
        runtime_opt = str(getattr(args, "runtime_opt", runtime_opt) or runtime_opt)
    env_opt = str(os.environ.get("COLA_RUNTIME_OPT", "")).strip()
    if env_opt:
        runtime_opt = env_opt
    runtime_opt = runtime_opt.strip().lower()
    if not runtime_opt:
        runtime_opt = "none"
    if runtime_opt in {"none", "compile", "cuda_graph"}:
        return runtime_opt
    if runtime_opt != "tf32":
        raise ValueError(f"Unsupported runtime_opt: {runtime_opt}")
    if torch.cuda.is_available():
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    return runtime_opt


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
