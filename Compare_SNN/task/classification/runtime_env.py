"""Runtime environment checks and convenience helpers for SNN tasks."""

from __future__ import annotations

import os


def _normalize_positive_int_env(name: str) -> None:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return
    try:
        parsed_value = int(str(raw_value).strip())
    except ValueError:
        os.environ.pop(name, None)
        return
    if parsed_value <= 0:
        os.environ.pop(name, None)
        return
    os.environ[name] = str(parsed_value)


def configure_runtime_environment() -> None:
    # CuBLAS reproducibility must be configured before the first CUDA context is created.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Some container shells export invalid OpenMP thread counts (for example empty strings).
    # Drop those values before NumPy/PyTorch load libgomp so the process can continue cleanly.
    _normalize_positive_int_env("OMP_NUM_THREADS")
