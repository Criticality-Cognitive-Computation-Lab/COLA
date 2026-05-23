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
        alpha_energy_shrink: float = 0.0,
        loop_energy_shrink: float = 0.0,
        shared_prior_dims: int | Sequence[int] | None = None,
        shared_prior_factor: float = 0.0,
        alpha_shared_prior_factor: float | None = None,
        loop_shared_prior_factor: float | None = None,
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
        self.alpha_energy_shrink = float(alpha_energy_shrink)
        self.loop_energy_shrink = float(loop_energy_shrink)
        self.shared_prior_dims = shared_prior_dims
        self.shared_prior_factor = float(shared_prior_factor)
        self.alpha_shared_prior_factor = (
            float(shared_prior_factor) if alpha_shared_prior_factor is None else float(alpha_shared_prior_factor)
        )
        self.loop_shared_prior_factor = (
            float(shared_prior_factor) if loop_shared_prior_factor is None else float(loop_shared_prior_factor)
        )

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

    def reset_where(
        self,
        state: COLAState,
        reset_mask: torch.Tensor | None,
        *,
        batch_dim: int = 0,
    ) -> None:
        if reset_mask is None:
            return
        reset_mask = reset_mask.to(dtype=torch.bool)
        if reset_mask.ndim != 1:
            raise ValueError(f"reset_mask must be 1D, got shape={tuple(reset_mask.shape)}")

        state_tensors = (
            state.alpha_num,
            state.alpha_den,
            state.alpha_hat,
            state.loop_a2,
            state.loop_ab,
            state.loop_gain,
        )
        target_size = state_tensors[0].shape[batch_dim]
        if reset_mask.shape[0] != target_size:
            raise ValueError(
                f"reset_mask length {reset_mask.shape[0]} does not match state batch dim {target_size}"
            )

        view_shape = [1] * state_tensors[0].ndim
        view_shape[batch_dim] = target_size
        broadcast_mask = reset_mask.view(*view_shape)
        for tensor in state_tensors:
            tensor.masked_fill_(broadcast_mask, 0.0)

    def closed_form_delta(
        self,
        local_source: torch.Tensor,
        local_slope: torch.Tensor,
        loop_gain: torch.Tensor,
        *,
        extra_loop_term: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The denominator is the local linear fixed-point solve; clamp it away
        # from zero before dividing to avoid unstable updates.
        loop_term = loop_gain * local_slope
        if extra_loop_term is not None:
            loop_term = loop_term + extra_loop_term
        denominator = stabilize_denominator(
            1.0 - loop_term,
            floor=self.denom_floor,
        )
        return local_source / denominator

    def project_loop_gain(
        self,
        loop_gain: torch.Tensor,
        local_slope: torch.Tensor,
        *,
        extra_loop_term: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project `mu` so the closed-form denominator stays inside the stable region."""

        slope_abs = torch.abs(local_slope).clamp_min(self.epsilon)
        budget = torch.full_like(slope_abs, 1.0 - self.denom_floor)
        if extra_loop_term is not None:
            budget = (budget - extra_loop_term.abs()).clamp_min(0.0)
        safe_cap = budget / slope_abs
        return torch.clamp(loop_gain, min=-safe_cap, max=safe_cap)

    def closed_form_delta_phase_block(
        self,
        local_source_z: torch.Tensor,
        local_source_y: torch.Tensor,
        local_slope_z: torch.Tensor,
        local_slope_y: torch.Tensor,
        loop_gain_z: torch.Tensor,
        loop_gain_y: torch.Tensor,
        *,
        cross_gain_z_from_y: torch.Tensor | None = None,
        cross_gain_y_from_z: torch.Tensor | None = None,
        extra_loop_term: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        diag_loop_z = loop_gain_z * local_slope_z
        diag_loop_y = loop_gain_y * local_slope_y
        if extra_loop_term is not None:
            extra_loop_z, extra_loop_y = torch.chunk(extra_loop_term, 2, dim=-1)
            diag_loop_z = diag_loop_z + extra_loop_z
            diag_loop_y = diag_loop_y + extra_loop_y

        cross_loop_z = torch.zeros_like(diag_loop_z)
        if cross_gain_z_from_y is not None:
            cross_loop_z = cross_gain_z_from_y * local_slope_z
            cross_budget_z = ((1.0 - self.denom_floor) - diag_loop_z.abs()).clamp_min(0.0)
            cross_loop_z = torch.clamp(cross_loop_z, min=-cross_budget_z, max=cross_budget_z)

        cross_loop_y = torch.zeros_like(diag_loop_y)
        if cross_gain_y_from_z is not None:
            cross_loop_y = cross_gain_y_from_z * local_slope_y
            cross_budget_y = ((1.0 - self.denom_floor) - diag_loop_y.abs()).clamp_min(0.0)
            cross_loop_y = torch.clamp(cross_loop_y, min=-cross_budget_y, max=cross_budget_y)

        denominator_z = stabilize_denominator(1.0 - diag_loop_z, floor=self.denom_floor)
        denominator_y = stabilize_denominator(1.0 - diag_loop_y, floor=self.denom_floor)
        determinant = stabilize_denominator(
            denominator_z * denominator_y - cross_loop_z * cross_loop_y,
            floor=self.denom_floor,
        )
        delta_z = (local_source_z * denominator_y + local_source_y * cross_loop_z) / determinant
        delta_y = (local_source_y * denominator_z + local_source_z * cross_loop_y) / determinant
        return delta_z, delta_y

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
        self._blend_shared_prior_(state.alpha_num, factor=self.alpha_shared_prior_factor)
        self._blend_shared_prior_(state.alpha_den, factor=self.alpha_shared_prior_factor)
        raw_alpha = state.alpha_num / (state.alpha_den + self.epsilon)
        if self.alpha_energy_shrink > 0.0:
            alpha_confidence = state.alpha_den / (state.alpha_den + self.alpha_energy_shrink)
            raw_alpha = raw_alpha * alpha_confidence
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
        self.update_loop_gain_cross_residual(
            state,
            feedback,
            local_slope,
            prev_feedback,
            prev_local_slope,
            alpha=alpha,
            weights=weights,
        )

    def update_loop_gain_cross_residual(
        self,
        state: COLAState,
        feedback: torch.Tensor,
        local_slope: torch.Tensor,
        prev_feedback: torch.Tensor | None,
        prev_local_slope: torch.Tensor | None,
        *,
        alpha: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> None:
        if prev_feedback is None or prev_local_slope is None:
            return
        a_s = alpha * local_slope * prev_feedback - prev_local_slope * feedback
        b_s = alpha * prev_feedback - feedback
        self._update_loop_gain_from_terms(
            state=state,
            a_s=a_s,
            b_s=b_s,
            local_slope=local_slope,
            weights=weights,
        )

    def blend_loop_gain_residual_prior(
        self,
        state: COLAState,
        feedback: torch.Tensor,
        local_slope: torch.Tensor,
        prev_feedback: torch.Tensor | None,
        prev_local_slope: torch.Tensor | None,
        *,
        target_local_slope: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        blend: float = 0.0,
    ) -> None:
        if blend <= 0.0 or prev_feedback is None or prev_local_slope is None:
            return
        alpha = state.alpha_hat
        a_s = alpha * local_slope * prev_feedback - prev_local_slope * feedback
        b_s = alpha * prev_feedback - feedback
        prior_a2 = reduce_mean(
            a_s.square(),
            self.reduction_dims,
            keepdim=self.keepdim,
            weights=weights,
            eps=self.epsilon,
        )
        prior_ab = reduce_mean(
            a_s * b_s,
            self.reduction_dims,
            keepdim=self.keepdim,
            weights=weights,
            eps=self.epsilon,
        )
        prior_a2 = self._match_moment_shape(prior_a2, state.loop_a2)
        prior_ab = self._match_moment_shape(prior_ab, state.loop_ab)
        blend = float(min(max(blend, 0.0), 1.0))
        state.loop_a2.lerp_(prior_a2, blend)
        state.loop_ab.lerp_(prior_ab, blend)
        self._refresh_loop_gain_from_moments(
            state=state,
            local_slope=target_local_slope if target_local_slope is not None else local_slope,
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
        self._blend_shared_prior_(state.loop_a2, factor=self.loop_shared_prior_factor)
        self._blend_shared_prior_(state.loop_ab, factor=self.loop_shared_prior_factor)
        self._refresh_loop_gain_from_moments(state=state, local_slope=local_slope)

    def _refresh_loop_gain_from_moments(
        self,
        *,
        state: COLAState,
        local_slope: torch.Tensor,
    ) -> None:
        raw_loop_gain = state.loop_ab / (state.loop_a2 + self.epsilon)
        if self.loop_energy_shrink > 0.0:
            loop_confidence = state.loop_a2 / (state.loop_a2 + self.loop_energy_shrink)
            raw_loop_gain = raw_loop_gain * loop_confidence
        slope_cap = reduce_amax(torch.abs(local_slope), self.reduction_dims, keepdim=self.keepdim) + 1e-12
        safe_cap = (1.0 - self.denom_floor) / slope_cap
        cap = torch.minimum(safe_cap, torch.full_like(safe_cap, self.loop_cap))
        state.loop_gain.copy_(torch.clamp(raw_loop_gain, min=-cap, max=cap))

    def _match_moment_shape(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if source.shape == target.shape:
            return source
        if source.ndim != target.ndim:
            raise ValueError(
                "COLA prior moments must match target ndim; "
                f"got source shape={tuple(source.shape)} target shape={tuple(target.shape)}"
            )
        aligned = source
        for dim, (src_size, target_size) in enumerate(zip(tuple(aligned.shape), tuple(target.shape))):
            if src_size != target_size and src_size != 1 and target_size != 1:
                aligned = aligned.mean(dim=dim, keepdim=True)
        try:
            return aligned.expand_as(target)
        except RuntimeError as exc:
            raise ValueError(
                "COLA prior moments could not be broadcast to the target state shape; "
                f"source shape={tuple(source.shape)} target shape={tuple(target.shape)}"
            ) from exc

    def _blend_shared_prior_(self, tensor: torch.Tensor, *, factor: float | None = None) -> None:
        if factor is None:
            factor = self.shared_prior_factor
        dims = self.shared_prior_dims
        if factor <= 0.0 or dims is None:
            return
        if isinstance(dims, int):
            reduce_dims = (dims,)
        else:
            reduce_dims = tuple(int(dim) for dim in dims)
        if not reduce_dims:
            return
        ndim = tensor.ndim
        normalized_dims = tuple(sorted({dim if dim >= 0 else ndim + dim for dim in reduce_dims}))
        if any(dim < 0 or dim >= ndim for dim in normalized_dims):
            raise ValueError(f"shared_prior_dims={reduce_dims!r} is invalid for tensor with {ndim} dims")
        shared_prior = tensor.mean(dim=normalized_dims, keepdim=True)
        tensor.lerp_(shared_prior, factor)
