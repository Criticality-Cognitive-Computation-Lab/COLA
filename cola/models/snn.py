"""COLA wrappers for spiking neural network layers."""

from __future__ import annotations

from ..update_rule import COLAUpdateRule


def build_snn_cola_rule(
    *,
    alpha_rho: float = 0.995,
    alpha_clip_min: float = -0.99,
    alpha_clip_max: float = 0.99,
    mu_rho: float = 0.98,
    mu_cap: float = 0.99,
    denom_floor: float = 1e-3,
    epsilon: float = 1e-8,
) -> COLAUpdateRule:
    return COLAUpdateRule(
        reduction_dims=0,
        keepdim=False,
        alpha_rho=alpha_rho,
        alpha_clip_min=alpha_clip_min,
        alpha_clip_max=alpha_clip_max,
        loop_rho=mu_rho,
        loop_cap=mu_cap,
        denom_floor=denom_floor,
        epsilon=epsilon,
    )
