"""Output artifact helpers for comparison runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunArtifactPaths:
    """Standard output locations for a comparison run."""

    output_dir: Path
    tag: str

    def json(self, name: str) -> Path:
        return self.output_dir / f"{self.tag}_{name}.json"

    def csv(self, name: str) -> Path:
        return self.output_dir / f"{self.tag}_{name}.csv"

    def figure(self, name: str, suffix: str = "png") -> Path:
        return self.output_dir / f"{self.tag}_{name}.{suffix}"


def ensure_output_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build_plot_path(output_dir: str | Path, tag: str, suffix: str) -> str:
    return str(ensure_output_dir(output_dir) / f"{tag}_{suffix}.png")


def _json_default(value: Any) -> Any:
    try:
        import numpy as np
        import torch
    except Exception:
        np = None  # type: ignore[assignment]
        torch = None  # type: ignore[assignment]
    if torch is not None and torch.is_tensor(value):
        if value.ndim == 0:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if np is not None and isinstance(value, np.ndarray):
        return value.tolist()
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return target
