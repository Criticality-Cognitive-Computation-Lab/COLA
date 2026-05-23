"""Numerical helpers shared by the COLA local update rules."""

from __future__ import annotations

from typing import Sequence

import torch


def normalize_reduction_dims(dims: int | Sequence[int] | None) -> tuple[int, ...]:
    if dims is None:
        return ()
    if isinstance(dims, int):
        return (dims,)
    return tuple(int(dim) for dim in dims)


def reduce_mean(
    value: torch.Tensor,
    dims: int | Sequence[int] | None,
    *,
    keepdim: bool,
    weights: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    reduce_dims = normalize_reduction_dims(dims)
    if not reduce_dims:
        return value
    if weights is None:
        return value.mean(dim=reduce_dims, keepdim=keepdim)
    weighted = value * weights
    numerator = weighted.sum(dim=reduce_dims, keepdim=keepdim)
    denominator = weights.sum(dim=reduce_dims, keepdim=keepdim).clamp_min(eps)
    return numerator / denominator


def reduce_amax(
    value: torch.Tensor,
    dims: int | Sequence[int] | None,
    *,
    keepdim: bool,
) -> torch.Tensor:
    reduce_dims = normalize_reduction_dims(dims)
    if not reduce_dims:
        return value
    return torch.amax(value, dim=reduce_dims, keepdim=keepdim)


def stabilize_denominator(
    denominator: torch.Tensor,
    *,
    floor: float,
) -> torch.Tensor:
    floor_value = float(floor)
    return torch.where(
        denominator.abs() < floor_value,
        floor_value * torch.sign(denominator + 1e-12),
        denominator,
    )
