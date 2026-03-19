"""State tracking and closed-form local update logic for COLA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from .utils import reduce_amax, reduce_mean, stabilize_denominator


@dataclass
class COLAState:
    """Running statistics needed by the local COLA closed-form update."""

    alpha_num: torch.Tensor
    alpha_den: torch.Tensor
    alpha_hat: torch.Tensor
    loop_a2: torch.Tensor
    loop_ab: torch.Tensor
    loop_gain: torch.Tensor


class COLAUpdateRule(nn.Module):
    """Maintain the moving coefficients used by the COLA local rule."""

    def __init__(
        self,
        *,
        reduction_dims: int | Sequence[int] | None,
        keepdim: bool,
        alpha_rho: float = 0.995,
        alpha_clip_min: float = -0.99,
        alpha_clip_max: float = 0.99,
        loop_rho: float = 0.98,
        loop_cap: float = 0.99,
        denom_floor: float = 1e-3,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.reduction_dims = reduction_dims
        self.keepdim = bool(keepdim)
        self.alpha_rho = float(alpha_rho)
        self.alpha_clip_min = float(alpha_clip_min)
        self.alpha_clip_max = float(alpha_clip_max)
        self.loop_rho = float(loop_rho)
        self.loop_cap = float(loop_cap)
        self.denom_floor = float(denom_floor)
        self.epsilon = float(epsilon)

    def build_state(
        self,
        shape: Sequence[int] | torch.Size,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> COLAState:
        # Each statistic mirrors the local state shape so the rule can be
        # applied elementwise or after a configured reduction.
        base = torch.zeros(tuple(int(dim) for dim in shape), dtype=dtype, device=device)
        return COLAState(
            alpha_num=base.clone(),
            alpha_den=base.clone(),
            alpha_hat=base.clone(),
            loop_a2=base.clone(),
            loop_ab=base.clone(),
            loop_gain=base.clone(),
        )

    def closed_form_delta(
        self,
        local_source: torch.Tensor,
        local_slope: torch.Tensor,
        loop_gain: torch.Tensor,
    ) -> torch.Tensor:
        # The denominator is the local linear fixed-point solve; clamp it away
        # from zero before dividing to avoid unstable updates.
        denominator = stabilize_denominator(
            1.0 - loop_gain * local_slope,
            floor=self.denom_floor,
        )
        return local_source / denominator

    def update_alpha(
        self,
        state: COLAState,
        delta_tilde: torch.Tensor,
        prev_delta_tilde: torch.Tensor | None,
        *,
        weights: torch.Tensor | None = None,
    ) -> None:
        # Alpha tracks the lag-one correlation between successive local updates
        # and is later clipped into a stable autoregressive range.
        if prev_delta_tilde is None:
            return
        dtp_mean = reduce_mean(
            delta_tilde * prev_delta_tilde,
            self.reduction_dims,
            keepdim=self.keepdim,
            weights=weights,
            eps=self.epsilon,
        )
        dpp_mean = reduce_mean(
            prev_delta_tilde.square(),
            self.reduction_dims,
            keepdim=self.keepdim,
            weights=weights,
            eps=self.epsilon,
        )
        state.alpha_num.mul_(self.alpha_rho).add_(dtp_mean, alpha=1.0 - self.alpha_rho)
        state.alpha_den.mul_(self.alpha_rho).add_(dpp_mean, alpha=1.0 - self.alpha_rho)
        raw_alpha = state.alpha_num / (state.alpha_den + self.epsilon)
        state.alpha_hat.copy_(torch.clamp(raw_alpha, self.alpha_clip_min, self.alpha_clip_max))

    def update_loop_gain_standard(
        self,
        state: COLAState,
        feedback: torch.Tensor,
        local_slope: torch.Tensor,
        prev_feedback: torch.Tensor | None,
        prev_local_slope: torch.Tensor | None,
        *,
        weights: torch.Tensor | None = None,
    ) -> None:
        if prev_feedback is None or prev_local_slope is None:
            return
        alpha = state.alpha_hat
        a_s = prev_local_slope * local_slope * (alpha * prev_feedback - feedback)
        b_s = alpha * prev_local_slope * prev_feedback - local_slope * feedback
        self._update_loop_gain_from_terms(
            state=state,
            a_s=a_s,
            b_s=b_s,
            local_slope=local_slope,
            weights=weights,
        )

    def update_loop_gain_residual(
        self,
        state: COLAState,
        feedback: torch.Tensor,
        local_slope: torch.Tensor,
        prev_feedback: torch.Tensor | None,
        prev_local_slope: torch.Tensor | None,
        *,
        weights: torch.Tensor | None = None,
    ) -> None:
        if prev_feedback is None or prev_local_slope is None:
            return
        alpha = state.alpha_hat
        a_s = alpha * local_slope * prev_feedback - prev_local_slope * feedback
        b_s = alpha * prev_feedback - feedback
        self._update_loop_gain_from_terms(
            state=state,
            a_s=a_s,
            b_s=b_s,
            local_slope=local_slope,
            weights=weights,
        )

    def _update_loop_gain_from_terms(
        self,
        *,
        state: COLAState,
        a_s: torch.Tensor,
        b_s: torch.Tensor,
        local_slope: torch.Tensor,
        weights: torch.Tensor | None,
    ) -> None:
        # Estimate the effective loop gain from running second-order statistics
        # and cap it so the closed-form solve stays well-posed.
        a2 = reduce_mean(
            a_s.square(),
            self.reduction_dims,
            keepdim=self.keepdim,
            weights=weights,
            eps=self.epsilon,
        )
        ab = reduce_mean(
            a_s * b_s,
            self.reduction_dims,
            keepdim=self.keepdim,
            weights=weights,
            eps=self.epsilon,
        )
        state.loop_a2.mul_(self.loop_rho).add_(a2, alpha=1.0 - self.loop_rho)
        state.loop_ab.mul_(self.loop_rho).add_(ab, alpha=1.0 - self.loop_rho)
        raw_loop_gain = state.loop_ab / (state.loop_a2 + self.epsilon)
        slope_cap = reduce_amax(torch.abs(local_slope), self.reduction_dims, keepdim=self.keepdim) + 1e-12
        safe_cap = (1.0 - self.denom_floor) / slope_cap
        cap = torch.minimum(safe_cap, torch.full_like(safe_cap, self.loop_cap))
        state.loop_gain.copy_(torch.clamp(raw_loop_gain, min=-cap, max=cap))
