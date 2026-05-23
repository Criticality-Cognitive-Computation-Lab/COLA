"""COLA wrappers for convolutional recurrent blocks."""

from __future__ import annotations

from ..update_rule import COLAUpdateRule


def build_cnn_cola_rule(
    *,
    lambda_window: int = 50,
    alpha_rho: float = 0.995,
    alpha_clip_min: float = -0.99,
    alpha_clip_max: float = 0.99,
    lambda_cap: float = 0.99,
    denom_floor: float = 1e-3,
    epsilon: float = 1e-8,
    alpha_energy_shrink: float = 0.0,
    loop_energy_shrink: float = 0.0,
) -> COLAUpdateRule:
    window = max(2, int(lambda_window))
    loop_rho = (window - 1) / window
    return COLAUpdateRule(
        reduction_dims=(0, 2, 3),
        keepdim=True,
        alpha_rho=alpha_rho,
        alpha_clip_min=alpha_clip_min,
        alpha_clip_max=alpha_clip_max,
        loop_rho=loop_rho,
        loop_cap=lambda_cap,
        denom_floor=denom_floor,
        epsilon=epsilon,
        alpha_energy_shrink=alpha_energy_shrink,
        loop_energy_shrink=loop_energy_shrink,
    )
