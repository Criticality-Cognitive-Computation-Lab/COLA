"""Second-order local-trace COLA variants for oscillatory credit assignment."""

# [Module Guide]
# - Imports And Dependencies: line 16
# - Runtime Setup And Shared Configuration: line 29
# - Functions And Task Logic: line 60
# - Classes And Data Containers: line 70
# - Function `_stabilize_denominator`: line 62
# - Class `SecondOrderTraceCOLARNN`: line 72
# - Class `AR2TraceCOLARNN`: line 429
# - Class `OscillatorTraceCOLARNN`: line 435
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
HERE = Path(__file__).resolve()
PROJECT_ROOT = HERE.parents[2]
COMPARE_DIR = PROJECT_ROOT / "Compare_RNN"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(COMPARE_DIR) not in sys.path:
    sys.path.insert(0, str(COMPARE_DIR))

from cola.models.rnn import build_rnn_cola_rule  # noqa: E402
from task.common.sequence_core import (  # noqa: E402
    DEFAULT_DEVICE,
    _rnn_readout,
    _rnn_step,
    clip_gradients,
    evaluate_regression_mse,
    resolve_device,
    to_tensor,
)

from hypothesis_validation.stage4.common import (  # noqa: E402
    collect_true_delta,
    finite_median,
    score_second_order_trace_fit,
    summarize_oracle_fit,
    summarize_second_order_coefficients,
)


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def _stabilize_denominator(x: torch.Tensor, floor: float) -> torch.Tensor:
    floor_t = float(max(floor, 1e-6))
    sign = torch.sign(x)
    sign = torch.where(sign == 0.0, torch.ones_like(sign), sign)
    return torch.where(torch.abs(x) < floor_t, sign * floor_t, x)


# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class SecondOrderTraceCOLARNN:
    """COLA with a trainable second-order local credit model.

    The scalar COLA assumption uses `delta_t ~= alpha * delta_{t-1}`.
    This class upgrades the local trace to

        delta_t ~= a1 * delta_{t-1} + a2 * delta_{t-2},

    which leads to the online closed-form update

        delta_t = (source_t + lambda_t * u_t * a2 * delta_{t-1})
                  / (1 - lambda_t * u_t * a1).
    """

    trace_kind = "ar2"

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        eta: float = 1e-3,
        coeff_rho: float = 0.995,
        trace_rho_max: float = 0.99,
        lambda_window: int = 50,
        lambda_cap: float = 0.99,
        denom_floor: float = 1e-3,
        loss_mode: str = "mse",
        max_grad_norm: float = 5.0,
        seed: int | None = None,
        device: torch.device | str | None = None,
        residual_gate: float = 1.0,
        freeze_trace: bool = False,
        freeze_loop_gain: bool = False,
    ) -> None:
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")

        rng = np.random.default_rng(seed)
        self.device = resolve_device(device or DEFAULT_DEVICE)
        self.hidden_size = int(hidden_size)
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.loss_mode = str(loss_mode)
        self.max_grad_norm = float(max_grad_norm)
        self.epsilon = 1e-8
        self.coeff_rho = float(coeff_rho)
        self.trace_rho_max = float(max(1e-3, min(trace_rho_max, 0.999)))
        self.lambda_cap = float(lambda_cap)
        self.denom_floor = float(denom_floor)
        self.residual_gate = float(max(0.0, min(residual_gate, 1.0)))
        self.freeze_trace = bool(freeze_trace)
        self.freeze_loop_gain = bool(freeze_loop_gain)
        self.step_weights: torch.Tensor | None = None
        self._zero_hidden_cache: dict[int, torch.Tensor] = {}
        self.scalar_rule = build_rnn_cola_rule(
            lambda_window=int(lambda_window),
            alpha_rho=float(coeff_rho),
            alpha_clip_min=-float(self.trace_rho_max),
            alpha_clip_max=float(self.trace_rho_max),
            lambda_cap=float(lambda_cap),
            denom_floor=float(denom_floor),
            epsilon=float(self.epsilon),
        )

        input_scale = min(0.1, 1.0 / math.sqrt(max(1, self.input_size)))
        self.W_xh = to_tensor(
            rng.standard_normal((self.hidden_size, self.input_size)).astype(np.float32) * input_scale,
            self.device,
        )
        self.W_hh = to_tensor(
            rng.standard_normal((self.hidden_size, self.hidden_size)).astype(np.float32),
            self.device,
        )
        self.b_h = torch.zeros((self.hidden_size, 1), dtype=torch.float32, device=self.device)
        self.W_hy = to_tensor(
            rng.standard_normal((self.output_size, self.hidden_size)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((self.output_size, 1), dtype=torch.float32, device=self.device)
        self.reset_learning_state()

    def reset_state_buffers(self) -> None:
        self._zero_hidden_cache = {}

    def reset_learning_state(self) -> None:
        base = torch.zeros((self.hidden_size, 1), dtype=torch.float32, device=self.device)
        self.scalar_state = self.scalar_rule.build_state((self.hidden_size, 1), device=self.device)
        self.lambda_vals = self.scalar_state.loop_gain
        self.trace_s11 = base.clone()
        self.trace_s22 = base.clone()
        self.trace_s12 = base.clone()
        self.trace_sy1 = base.clone()
        self.trace_sy2 = base.clone()
        self.a1_hat = base.clone()
        self.a2_hat = base.clone()
        self.reset_state_buffers()

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        std_dev = float(g) / math.sqrt(self.hidden_size)
        self.W_hh = to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * std_dev,
            self.device,
        )

    def copy_from_scalar_model(self, source: Any, *, reset_trace: bool = True) -> None:
        with torch.no_grad():
            self.W_hh.copy_(source.W_hh.detach())
            self.W_xh.copy_(source.W_xh.detach())
            self.b_h.copy_(source.b_h.detach())
            self.W_hy.copy_(source.W_hy.detach())
            self.b_y.copy_(source.b_y.detach())
            self.lambda_vals.copy_(source.lambda_vals.detach())
            if reset_trace:
                alpha = source.alpha_hat.detach()
                self.a1_hat.copy_(torch.clamp(alpha, min=-self.trace_rho_max, max=self.trace_rho_max))
                self.a2_hat.zero_()
                self.trace_s11.zero_()
                self.trace_s22.zero_()
                self.trace_s12.zero_()
                self.trace_sy1.zero_()
                self.trace_sy2.zero_()
        self.reset_state_buffers()

    def get_zero_hidden_state(self, batch_size: int) -> torch.Tensor:
        batch_size = int(batch_size)
        hidden = self._zero_hidden_cache.get(batch_size)
        if hidden is None or hidden.device != self.device:
            hidden = torch.zeros((self.hidden_size, batch_size), dtype=torch.float32, device=self.device)
            self._zero_hidden_cache[batch_size] = hidden
        else:
            hidden.zero_()
        return hidden

    def _project_trace_coefficients(
        self,
        a1_raw: torch.Tensor,
        a2_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rho = float(self.trace_rho_max)
        eps = 1e-4
        b1_raw = a1_raw / rho
        b2_raw = a2_raw / (rho * rho)
        b2 = torch.clamp(b2_raw, min=-1.0 + eps, max=1.0 - eps)
        lower = -1.0 - b2 + eps
        upper = 1.0 + b2 - eps
        b1 = torch.minimum(torch.maximum(b1_raw, lower), upper)
        return rho * b1, (rho * rho) * b2

    def _solve_raw_trace_coefficients(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        det = (self.trace_s11 * self.trace_s22) - (self.trace_s12 * self.trace_s12)
        valid = det.abs() > 1e-7
        safe_det = torch.where(valid, det, torch.ones_like(det))
        a1_raw = ((self.trace_sy1 * self.trace_s22) - (self.trace_sy2 * self.trace_s12)) / safe_det
        a2_raw = ((self.trace_sy2 * self.trace_s11) - (self.trace_sy1 * self.trace_s12)) / safe_det
        return a1_raw, a2_raw, valid

    def _update_trace_coefficients(
        self,
        delta_t: torch.Tensor,
        prev_delta: torch.Tensor,
        prev_prev_delta: torch.Tensor,
    ) -> None:
        if self.freeze_trace:
            return

        one_minus = 1.0 - self.coeff_rho
        s11 = torch.mean(prev_delta.square(), dim=1, keepdim=True)
        s22 = torch.mean(prev_prev_delta.square(), dim=1, keepdim=True)
        s12 = torch.mean(prev_delta * prev_prev_delta, dim=1, keepdim=True)
        sy1 = torch.mean(delta_t * prev_delta, dim=1, keepdim=True)
        sy2 = torch.mean(delta_t * prev_prev_delta, dim=1, keepdim=True)

        self.trace_s11.mul_(self.coeff_rho).add_(s11, alpha=one_minus)
        self.trace_s22.mul_(self.coeff_rho).add_(s22, alpha=one_minus)
        self.trace_s12.mul_(self.coeff_rho).add_(s12, alpha=one_minus)
        self.trace_sy1.mul_(self.coeff_rho).add_(sy1, alpha=one_minus)
        self.trace_sy2.mul_(self.coeff_rho).add_(sy2, alpha=one_minus)

        a1_raw, a2_raw, valid = self._solve_raw_trace_coefficients()
        a1_proj, a2_proj = self._project_trace_coefficients(a1_raw, a2_raw)
        self.a1_hat.copy_(torch.where(valid, a1_proj, self.a1_hat))
        self.a2_hat.copy_(torch.where(valid, a2_proj, self.a2_hat))

    def _run_one_cycle_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        return_loss: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        total_cycle_loss = torch.zeros((), device=self.device) if return_loss else None
        track_loss = total_cycle_loss is not None
        batch_size = int(inputs.shape[0])
        time_steps = int(inputs.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        if return_loss:
            weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
            weight_norm = max(weight_norm, 1.0)
        else:
            weight_norm = 1.0

        prev_delta = torch.zeros((self.hidden_size, batch_size), dtype=torch.float32, device=self.device)
        prev_prev_delta = torch.zeros_like(prev_delta)
        prev_g: torch.Tensor | None = None
        prev_u: torch.Tensor | None = None
        inv_batch = 1.0 / float(batch_size)
        inputs_time_major = inputs.permute(2, 1, 0).contiguous()
        targets_time_major = targets.permute(2, 1, 0).contiguous()

        with torch.no_grad():
            for t in range(time_steps):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                input_t = inputs_time_major[t]
                target_t = targets_time_major[t]

                h_t = _rnn_step(h_prev, input_t, self.W_hh, self.W_xh, self.b_h)
                y_hat_t = _rnn_readout(h_t, self.W_hy, self.b_y)

                error_t = y_hat_t - target_t
                dL_dyhat = error_t
                if track_loss:
                    loss_t = 0.5 * torch.mean(torch.sum(error_t.square(), dim=0))
                if step_weights is not None:
                    dL_dyhat = dL_dyhat * step_weight
                    if track_loss:
                        loss_t = loss_t * step_weight
                if track_loss:
                    total_cycle_loss = total_cycle_loss + loss_t

                g_t = self.W_hy.T @ dL_dyhat
                u_t = 1.0 - h_t.square()
                source_t = u_t * g_t

                drive = self.lambda_vals * u_t
                denom = _stabilize_denominator(1.0 - drive * self.a1_hat, self.denom_floor)
                propagated = (drive * self.a2_hat * prev_delta) / denom
                delta_t = (source_t / denom) + (self.residual_gate * propagated)

                dW_hh = (delta_t @ h_prev.T) * inv_batch
                dW_xh = (delta_t @ input_t.T) * inv_batch
                db_h = torch.mean(delta_t, dim=1, keepdim=True)
                dW_hy = (dL_dyhat @ h_t.T) * inv_batch
                db_y = torch.mean(dL_dyhat, dim=1, keepdim=True)
                dW_hh, dW_xh, db_h, dW_hy, db_y = clip_gradients(
                    [dW_hh, dW_xh, db_h, dW_hy, db_y],
                    self.max_grad_norm,
                )

                self.W_hh.add_(-self.eta * dW_hh)
                self.W_xh.add_(-self.eta * dW_xh)
                self.b_h.add_(-self.eta * db_h)
                self.W_hy.add_(-self.eta * dW_hy)
                self.b_y.add_(-self.eta * db_y)

                self._update_trace_coefficients(delta_t, prev_delta, prev_prev_delta)
                if not self.freeze_loop_gain:
                    self.scalar_rule.update_loop_gain_standard(
                        self.scalar_state,
                        g_t,
                        u_t,
                        prev_g,
                        prev_u,
                    )

                prev_prev_delta = prev_delta
                prev_delta = delta_t
                prev_g = g_t
                prev_u = u_t
                h_prev = h_t

        loss_out = None if total_cycle_loss is None else (total_cycle_loss / weight_norm)
        return loss_out, h_prev

    def run_one_cycle_and_update_directly(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor,
    ) -> tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        targets = to_tensor(targets_cycle, self.device, dtype=torch.float32)
        h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
        loss_out, h_prev = self._run_one_cycle_core(inputs, targets, h_prev, return_loss=True)
        if loss_out is None:
            return 0.0, h_prev
        return float(loss_out.item()), h_prev

    def run_one_cycle_and_update_directly_noloss(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        targets = to_tensor(targets_cycle, self.device, dtype=torch.float32)
        h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
        _, h_prev = self._run_one_cycle_core(inputs, targets, h_prev, return_loss=False)
        return h_prev

    def forward_cycle(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
        outputs: list[torch.Tensor] = []
        inputs_time_major = inputs.permute(2, 1, 0).contiguous()
        with torch.no_grad():
            for t in range(inputs.shape[2]):
                input_t = inputs_time_major[t]
                h_prev = _rnn_step(h_prev, input_t, self.W_hh, self.W_xh, self.b_h)
                outputs.append(_rnn_readout(h_prev, self.W_hy, self.b_y))
        return outputs, h_prev

    def coefficient_summary(self) -> dict[str, float | str]:
        a1 = self.a1_hat.detach().cpu().numpy().reshape(-1).astype(np.float64)
        a2 = self.a2_hat.detach().cpu().numpy().reshape(-1).astype(np.float64)
        lam = self.lambda_vals.detach().cpu().numpy().reshape(-1).astype(np.float64)
        summary = summarize_second_order_coefficients(a1, a2)
        summary["lambda_median"] = finite_median(lam)
        summary["trace_kind"] = self.trace_kind
        return summary

    def evaluate_model(
        self,
        label: str,
        test_inputs: np.ndarray,
        test_targets: np.ndarray,
        *,
        batch_size: int,
        probe_batch: int,
    ) -> dict[str, float | str]:
        probe_count = min(int(probe_batch), int(test_inputs.shape[0]))
        a1 = self.a1_hat.detach().cpu().numpy().reshape(-1).astype(np.float64)
        a2 = self.a2_hat.detach().cpu().numpy().reshape(-1).astype(np.float64)
        delta_true = collect_true_delta(self, test_inputs[:probe_count], test_targets[:probe_count])
        payload: dict[str, float | str] = {
            "label": str(label),
            "test_mse": float(evaluate_regression_mse(self, test_inputs, test_targets, batch_size=int(batch_size))),
        }
        payload.update(self.coefficient_summary())
        payload.update(score_second_order_trace_fit(delta_true, a1, a2))
        oracle = summarize_oracle_fit(delta_true)
        payload["oracle_delta_ar1_r2_mean"] = float(oracle["delta_ar1_r2_mean"])
        payload["oracle_delta_ar2_r2_mean"] = float(oracle["delta_ar2_r2_mean"])
        payload["oracle_delta_ar2_minus_ar1_mean"] = float(oracle["delta_ar2_minus_ar1_mean"])
        return payload


class AR2TraceCOLARNN(SecondOrderTraceCOLARNN):
    """Unconstrained second-order trace model."""

    trace_kind = "ar2"


class OscillatorTraceCOLARNN(SecondOrderTraceCOLARNN):
    """Complex-pole trace model implemented in real AR(2) form.

    The complex coefficient `alpha = r * exp(i * omega)` becomes

        a1 = 2 r cos(omega)
        a2 = -r^2

    in the equivalent real second-order recurrence.
    """

    trace_kind = "oscillator"

    def _project_trace_coefficients(
        self,
        a1_raw: torch.Tensor,
        a2_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rho = float(self.trace_rho_max)
        eps = 1e-4
        r_from_a2 = torch.sqrt(torch.clamp(-a2_raw, min=eps))
        r_from_a1 = 0.5 * torch.abs(a1_raw)
        r = torch.maximum(r_from_a2, r_from_a1)
        r = torch.clamp(r, min=eps, max=rho - eps)
        cos_omega = torch.clamp(a1_raw / (2.0 * r + self.epsilon), min=-1.0 + eps, max=1.0 - eps)
        a1_proj = 2.0 * r * cos_omega
        a2_proj = -(r * r)
        return a1_proj, a2_proj
