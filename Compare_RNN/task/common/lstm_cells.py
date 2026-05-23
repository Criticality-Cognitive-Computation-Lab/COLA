"""Experimental LSTM baselines for COLA and BPTT sequence tasks."""

# [Module Guide]
# - Imports And Dependencies: line 21
# - Runtime Setup And Shared Configuration: line 36
# - Functions And Task Logic: line 43
# - Classes And Data Containers: line 207
# - Function `resolve_device`: line 45
# - Function `to_tensor`: line 51
# - Function `clip_gradients`: line 61
# - Function `split_lstm_state`: line 72
# - Function `combine_lstm_state`: line 78
# - Function `_lstm_step_from_combined`: line 82
# - Function `calculate_lstm_lyapunov_exponent`: line 123
# - Class `TorchCOLALSTM`: line 209
# - Class `TorchBPTTLSTM`: line 810
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from cola.models.rnn import build_rnn_cola_rule
from cola.utils import reduce_amax, reduce_mean, stabilize_denominator


# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LYAPUNOV_MIN_STEPS = 50


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def resolve_device(device: torch.device | str | None = None) -> torch.device:
    if device is None:
        return DEFAULT_DEVICE
    return torch.device(device)


def to_tensor(
    array: np.ndarray | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if torch.is_tensor(array):
        return array.to(device=device, dtype=dtype)
    return torch.as_tensor(array, dtype=dtype, device=device)


def clip_gradients(tensors: List[torch.Tensor], max_norm: float) -> List[torch.Tensor]:
    if max_norm <= 0:
        return tensors
    total_norm_sq = torch.zeros((), dtype=torch.float32, device=tensors[0].device)
    for tensor in tensors:
        total_norm_sq = total_norm_sq + torch.sum(tensor.detach() ** 2)
    total_norm = torch.sqrt(total_norm_sq)
    scale = torch.clamp(float(max_norm) / (total_norm + 1e-8), max=1.0)
    return [tensor * scale for tensor in tensors]


def split_lstm_state(state: torch.Tensor, hidden_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    h_prev = state[:hidden_size]
    c_prev = state[hidden_size:]
    return h_prev, c_prev


def combine_lstm_state(h_state: torch.Tensor, c_state: torch.Tensor) -> torch.Tensor:
    return torch.cat([h_state, c_state], dim=0)


def _lstm_step_from_combined(
    W_hh: torch.Tensor,
    W_xh: torch.Tensor,
    b_h: torch.Tensor,
    W_hy: torch.Tensor,
    b_y: torch.Tensor,
    input_t: torch.Tensor,
    h_prev: torch.Tensor,
    c_prev: torch.Tensor,
    hidden_size: int,
) -> Dict[str, torch.Tensor]:
    preact = W_hh @ h_prev + W_xh @ input_t + b_h
    a_i, a_f, a_o, a_g = torch.split(preact, hidden_size, dim=0)

    i_t = torch.sigmoid(a_i)
    f_t = torch.sigmoid(a_f)
    o_t = torch.sigmoid(a_o)
    g_t = torch.tanh(a_g)

    c_t = f_t * c_prev + i_t * g_t
    tanh_c_t = torch.tanh(c_t)
    h_t = o_t * tanh_c_t
    y_hat_t = W_hy @ h_t + b_y

    return {
        "preact": preact,
        "a_i": a_i,
        "a_f": a_f,
        "a_o": a_o,
        "a_g": a_g,
        "i_t": i_t,
        "f_t": f_t,
        "o_t": o_t,
        "g_t": g_t,
        "c_t": c_t,
        "tanh_c_t": tanh_c_t,
        "h_t": h_t,
        "y_hat_t": y_hat_t,
    }


def calculate_lstm_lyapunov_exponent(model: Any, driver_input: np.ndarray | torch.Tensor) -> float:
    hidden_size = int(model.hidden_size)
    state_size = hidden_size * 2
    device = resolve_device(getattr(model, "device", None))
    weight = getattr(model, "W_hh")
    if torch.is_tensor(weight):
        device = weight.device

    W_hh = to_tensor(getattr(model, "W_hh"), device, dtype=torch.float64)
    W_xh = to_tensor(getattr(model, "W_xh"), device, dtype=torch.float64)
    b_h = to_tensor(getattr(model, "b_h"), device, dtype=torch.float64).reshape(-1, 1)

    h_state = torch.zeros((hidden_size, 1), dtype=torch.float64, device=device)
    c_state = torch.zeros((hidden_size, 1), dtype=torch.float64, device=device)
    Q = torch.eye(state_size, dtype=torch.float64, device=device)
    log_r_diag_sum = torch.zeros(state_size, dtype=torch.float64, device=device)
    log_floor = 1e-12

    driver = to_tensor(driver_input, device, dtype=torch.float64)
    if driver.ndim == 1:
        driver = driver[:, None]
    time_steps = int(driver.shape[1])
    if time_steps < LYAPUNOV_MIN_STEPS:
        reps = int(math.ceil(LYAPUNOV_MIN_STEPS / max(time_steps, 1)))
        driver = driver.repeat(1, reps)
        time_steps = int(driver.shape[1])

    W_hi, W_hf, W_ho, W_hg = torch.split(W_hh, hidden_size, dim=0)
    for t in range(time_steps):
        input_t = driver[:, t].reshape(-1, 1)
        step = _lstm_step_from_combined(
            W_hh,
            W_xh,
            b_h,
            torch.zeros((1, hidden_size), dtype=torch.float64, device=device),
            torch.zeros((1, 1), dtype=torch.float64, device=device),
            input_t,
            h_state,
            c_state,
            hidden_size,
        )

        i_t = step["i_t"].flatten()
        f_t = step["f_t"].flatten()
        o_t = step["o_t"].flatten()
        g_t = step["g_t"].flatten()
        tanh_c_t = step["tanh_c_t"].flatten()
        c_prev = c_state.flatten()

        dc_dh = (
            (g_t * i_t * (1.0 - i_t))[:, None] * W_hi
            + (c_prev * f_t * (1.0 - f_t))[:, None] * W_hf
            + (i_t * (1.0 - g_t.square()))[:, None] * W_hg
        )
        dc_dc = torch.diag(f_t)
        dh_dh = (
            (tanh_c_t * o_t * (1.0 - o_t))[:, None] * W_ho
            + (o_t * (1.0 - tanh_c_t.square()))[:, None] * dc_dh
        )
        dh_dc = torch.diag(o_t * (1.0 - tanh_c_t.square()) * f_t)
        jacobian = torch.cat(
            [
                torch.cat([dh_dh, dh_dc], dim=1),
                torch.cat([dc_dh, dc_dc], dim=1),
            ],
            dim=0,
        )

        Z = jacobian @ Q
        try:
            Q, R = torch.linalg.qr(Z)
        except RuntimeError:
            return float("nan")

        r_diag_abs = torch.abs(torch.diag(R))
        log_r_diag_sum = log_r_diag_sum + torch.log(torch.clamp(r_diag_abs, min=log_floor))
        h_state = step["h_t"]
        c_state = step["c_t"]

    lyaps = log_r_diag_sum / max(time_steps, 1)
    return float(torch.max(lyaps).item())


# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class TorchCOLALSTM:
    """Experimental COLA updates for LSTM state and gate credit."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        eta: float = 1e-3,
        lambda_window: int = 50,
        alpha_rho: float = 0.995,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        seed: int | None = None,
        device: torch.device | str | None = None,
        runtime_opt: str = "none",
        cola_variant: str = "gate_local",
    ) -> None:
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        if cola_variant not in {"gate_local", "state_credit", "block_state"}:
            raise ValueError("cola_variant must be 'gate_local', 'state_credit' or 'block_state'.")
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.recurrent_kind = "lstm"
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.recurrent_state_size = int(hidden_size) * 2
        self.eta = float(eta)
        self.loss_mode = str(loss_mode)
        self.max_grad_norm = float(max_grad_norm)
        self.step_weights: torch.Tensor | None = None
        self.runtime_opt = "none"
        self.cola_variant = str(cola_variant)

        input_scale = min(0.1, 1.0 / math.sqrt(max(1, input_size)))
        self.W_xh = to_tensor(
            rng.standard_normal((4 * hidden_size, input_size)).astype(np.float32) * input_scale,
            self.device,
        )
        self.W_hh = to_tensor(
            rng.standard_normal((4 * hidden_size, hidden_size)).astype(np.float32) / math.sqrt(max(1, hidden_size)),
            self.device,
        )
        self.b_h = torch.zeros((4 * hidden_size, 1), dtype=torch.float32, device=self.device)
        self.b_h[hidden_size : 2 * hidden_size] = 1.0
        self.W_hy = to_tensor(
            rng.standard_normal((output_size, hidden_size)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((output_size, 1), dtype=torch.float32, device=self.device)

        self.lambda_window = max(2, int(lambda_window))
        self.lambda_rho = (self.lambda_window - 1) / self.lambda_window
        self.lambda_cap = 0.99
        self.denom_floor = 1e-3
        self.alpha_rho = float(alpha_rho)
        self.alpha_clip_min = -0.99
        self.alpha_clip_max = 0.99

        self.cola_rule = build_rnn_cola_rule(
            lambda_window=self.lambda_window,
            alpha_rho=self.alpha_rho,
            alpha_clip_min=self.alpha_clip_min,
            alpha_clip_max=self.alpha_clip_max,
            lambda_cap=self.lambda_cap,
            denom_floor=self.denom_floor,
        )
        self.reset_learning_state()

    def reset_learning_state(self) -> None:
        self.cola_state = self.cola_rule.build_state((4 * self.hidden_size, 1), device=self.device)
        self.alpha_num = self.cola_state.alpha_num
        self.alpha_den = self.cola_state.alpha_den
        self.alpha_hat = self.cola_state.alpha_hat
        self.S_A2 = self.cola_state.loop_a2
        self.S_AB = self.cola_state.loop_ab
        self.lambda_vals = self.cola_state.loop_gain
        self.hidden_cola_state = self.cola_rule.build_state((self.hidden_size, 1), device=self.device)
        self.hidden_alpha_num = self.hidden_cola_state.alpha_num
        self.hidden_alpha_den = self.hidden_cola_state.alpha_den
        self.hidden_alpha_hat = self.hidden_cola_state.alpha_hat
        self.hidden_S_A2 = self.hidden_cola_state.loop_a2
        self.hidden_S_AB = self.hidden_cola_state.loop_ab
        self.hidden_lambda_vals = self.hidden_cola_state.loop_gain
        self.cell_cola_state = self.cola_rule.build_state((self.hidden_size, 1), device=self.device)
        self.cell_alpha_num = self.cell_cola_state.alpha_num
        self.cell_alpha_den = self.cell_cola_state.alpha_den
        self.cell_alpha_hat = self.cell_cola_state.alpha_hat
        self.cell_S_A2 = self.cell_cola_state.loop_a2
        self.cell_S_AB = self.cell_cola_state.loop_ab
        self.cell_lambda_vals = self.cell_cola_state.loop_gain
        self.prev_e: torch.Tensor | None = None
        self.prev_g: torch.Tensor | None = None
        self.prev_delta: torch.Tensor | None = None

    def reset_state_buffers(self) -> None:
        return

    def reset_optimizer(self) -> None:
        return

    def get_zero_recurrent_state(self, batch_size: int) -> torch.Tensor:
        return torch.zeros((self.recurrent_state_size, int(batch_size)), dtype=torch.float32, device=self.device)

    def get_zero_hidden_state(self, batch_size: int) -> torch.Tensor:
        return self.get_zero_recurrent_state(batch_size)

    def _snapshot_exact_state(self) -> Dict[str, torch.Tensor]:
        return {
            "W_hh": self.W_hh.detach().clone(),
            "W_xh": self.W_xh.detach().clone(),
            "b_h": self.b_h.detach().clone(),
            "W_hy": self.W_hy.detach().clone(),
            "b_y": self.b_y.detach().clone(),
            "alpha_num": self.alpha_num.detach().clone(),
            "alpha_den": self.alpha_den.detach().clone(),
            "alpha_hat": self.alpha_hat.detach().clone(),
            "loop_a2": self.S_A2.detach().clone(),
            "loop_ab": self.S_AB.detach().clone(),
            "loop_gain": self.lambda_vals.detach().clone(),
            "hidden_alpha_num": self.hidden_alpha_num.detach().clone(),
            "hidden_alpha_den": self.hidden_alpha_den.detach().clone(),
            "hidden_alpha_hat": self.hidden_alpha_hat.detach().clone(),
            "hidden_loop_a2": self.hidden_S_A2.detach().clone(),
            "hidden_loop_ab": self.hidden_S_AB.detach().clone(),
            "hidden_loop_gain": self.hidden_lambda_vals.detach().clone(),
            "cell_alpha_num": self.cell_alpha_num.detach().clone(),
            "cell_alpha_den": self.cell_alpha_den.detach().clone(),
            "cell_alpha_hat": self.cell_alpha_hat.detach().clone(),
            "cell_loop_a2": self.cell_S_A2.detach().clone(),
            "cell_loop_ab": self.cell_S_AB.detach().clone(),
            "cell_loop_gain": self.cell_lambda_vals.detach().clone(),
        }

    def _restore_exact_state(self, snapshot: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.W_hh.copy_(snapshot["W_hh"])
            self.W_xh.copy_(snapshot["W_xh"])
            self.b_h.copy_(snapshot["b_h"])
            self.W_hy.copy_(snapshot["W_hy"])
            self.b_y.copy_(snapshot["b_y"])
            self.alpha_num.copy_(snapshot["alpha_num"])
            self.alpha_den.copy_(snapshot["alpha_den"])
            self.alpha_hat.copy_(snapshot["alpha_hat"])
            self.S_A2.copy_(snapshot["loop_a2"])
            self.S_AB.copy_(snapshot["loop_ab"])
            self.lambda_vals.copy_(snapshot["loop_gain"])
            self.hidden_alpha_num.copy_(snapshot["hidden_alpha_num"])
            self.hidden_alpha_den.copy_(snapshot["hidden_alpha_den"])
            self.hidden_alpha_hat.copy_(snapshot["hidden_alpha_hat"])
            self.hidden_S_A2.copy_(snapshot["hidden_loop_a2"])
            self.hidden_S_AB.copy_(snapshot["hidden_loop_ab"])
            self.hidden_lambda_vals.copy_(snapshot["hidden_loop_gain"])
            self.cell_alpha_num.copy_(snapshot["cell_alpha_num"])
            self.cell_alpha_den.copy_(snapshot["cell_alpha_den"])
            self.cell_alpha_hat.copy_(snapshot["cell_alpha_hat"])
            self.cell_S_A2.copy_(snapshot["cell_loop_a2"])
            self.cell_S_AB.copy_(snapshot["cell_loop_ab"])
            self.cell_lambda_vals.copy_(snapshot["cell_loop_gain"])

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        std_dev = float(g) / math.sqrt(max(1, self.hidden_size))
        new_w_hh = to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * std_dev,
            self.device,
        )
        with torch.no_grad():
            self.W_hh.copy_(new_w_hh)

    def calculate_lyapunov_exponent(self, driver_input: np.ndarray | torch.Tensor) -> float:
        return calculate_lstm_lyapunov_exponent(self, driver_input)

    def forward_step(self, input_t: torch.Tensor, state_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = split_lstm_state(state_prev, self.hidden_size)
        step = _lstm_step_from_combined(
            self.W_hh,
            self.W_xh,
            self.b_h,
            self.W_hy,
            self.b_y,
            input_t,
            h_prev,
            c_prev,
            self.hidden_size,
        )
        return step["y_hat_t"], combine_lstm_state(step["h_t"], step["c_t"])

    def forward_cycle(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        state_prev_cycle: np.ndarray | torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        state = to_tensor(state_prev_cycle, self.device, dtype=torch.float32)
        outputs: List[torch.Tensor] = []
        with torch.no_grad():
            for t in range(inputs.shape[2]):
                y_hat_t, state = self.forward_step(inputs[:, :, t].T, state)
                outputs.append(y_hat_t)
        return outputs, state

    def _loss_grad(self, y_hat_t: torch.Tensor, y_true_t: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.loss_mode == "ce":
            probs = torch.softmax(y_hat_t, dim=0)
            dL_dyhat = probs - y_true_t
            loss_t = -torch.mean(torch.sum(y_true_t * torch.log(probs + eps), dim=0))
        else:
            error = y_hat_t - y_true_t
            dL_dyhat = error
            loss_t = 0.5 * torch.mean(torch.sum(error**2, dim=0))
        return dL_dyhat, loss_t

    def _recurrent_diagonals(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        W_hi, W_hf, W_ho, W_hg = torch.split(self.W_hh, self.hidden_size, dim=0)
        return (
            torch.diagonal(W_hi, 0).reshape(-1, 1),
            torch.diagonal(W_hf, 0).reshape(-1, 1),
            torch.diagonal(W_ho, 0).reshape(-1, 1),
            torch.diagonal(W_hg, 0).reshape(-1, 1),
        )

    def _sync_gate_views_from_state_credit(self) -> None:
        # Keep the public gate-shaped statistics meaningful for exports and
        # diagnostics even when the active closure is solved in (h, c)-space.
        gate_alpha_num = torch.cat(
            [
                self.cell_alpha_num,
                self.cell_alpha_num,
                self.hidden_alpha_num,
                self.cell_alpha_num,
            ],
            dim=0,
        )
        gate_alpha_den = torch.cat(
            [
                self.cell_alpha_den,
                self.cell_alpha_den,
                self.hidden_alpha_den,
                self.cell_alpha_den,
            ],
            dim=0,
        )
        gate_alpha_hat = torch.cat(
            [
                self.cell_alpha_hat,
                self.cell_alpha_hat,
                self.hidden_alpha_hat,
                self.cell_alpha_hat,
            ],
            dim=0,
        )
        gate_loop_a2 = torch.cat(
            [
                self.cell_S_A2,
                self.cell_S_A2,
                self.hidden_S_A2,
                self.cell_S_A2,
            ],
            dim=0,
        )
        gate_loop_ab = torch.cat(
            [
                self.cell_S_AB,
                self.cell_S_AB,
                self.hidden_S_AB,
                self.cell_S_AB,
            ],
            dim=0,
        )
        gate_loop_gain = torch.cat(
            [
                self.cell_lambda_vals,
                self.cell_lambda_vals,
                self.hidden_lambda_vals,
                self.cell_lambda_vals,
            ],
            dim=0,
        )
        self.alpha_num.copy_(gate_alpha_num)
        self.alpha_den.copy_(gate_alpha_den)
        self.alpha_hat.copy_(gate_alpha_hat)
        self.S_A2.copy_(gate_loop_a2)
        self.S_AB.copy_(gate_loop_ab)
        self.lambda_vals.copy_(gate_loop_gain)

    def _compute_state_block_terms(
        self,
        step: Dict[str, torch.Tensor],
        c_prev: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        common = step["o_t"] * (1.0 - step["tanh_c_t"].square())
        slope_i = step["g_t"] * step["i_t"] * (1.0 - step["i_t"])
        slope_f = c_prev * step["f_t"] * (1.0 - step["f_t"])
        slope_o = step["tanh_c_t"] * step["o_t"] * (1.0 - step["o_t"])
        slope_g = step["i_t"] * (1.0 - step["g_t"].square())
        diag_hi, diag_hf, diag_ho, diag_hg = self._recurrent_diagonals()
        dc_dh_diag = slope_i * diag_hi + slope_f * diag_hf + slope_g * diag_hg
        dc_dc = step["f_t"]
        dh_dc_diag = common * dc_dc
        dh_dh_diag = slope_o * diag_ho + common * dc_dh_diag
        return {
            "common": common,
            "slope_i": slope_i,
            "slope_f": slope_f,
            "slope_o": slope_o,
            "slope_g": slope_g,
            "dc_dh_diag": dc_dh_diag,
            "dc_dc": dc_dc,
            "dh_dc_diag": dh_dc_diag,
            "dh_dh_diag": dh_dh_diag,
        }

    def _solve_state_block_credit(
        self,
        step: Dict[str, torch.Tensor],
        c_prev: torch.Tensor,
        g_h: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        block = self._compute_state_block_terms(step, c_prev)
        hidden_source = g_h
        cell_source = block["common"] * g_h
        a_term = 1.0 - self.hidden_lambda_vals * block["dh_dh_diag"]
        b_term = -self.hidden_lambda_vals * block["dh_dc_diag"]
        c_term = -self.cell_lambda_vals * block["dc_dh_diag"]
        d_term = 1.0 - self.cell_lambda_vals * block["dc_dc"]
        determinant = stabilize_denominator(
            a_term * d_term - b_term * c_term,
            floor=self.denom_floor,
        )
        hidden_credit = (d_term * hidden_source - b_term * cell_source) / determinant
        cell_credit = (-c_term * hidden_source + a_term * cell_source) / determinant
        delta_t = torch.cat(
            [
                block["slope_i"] * cell_credit,
                block["slope_f"] * cell_credit,
                block["slope_o"] * hidden_credit,
                block["slope_g"] * cell_credit,
            ],
            dim=0,
        )
        block["hidden_source"] = hidden_source
        block["cell_source"] = cell_source
        block["hidden_credit"] = hidden_credit
        block["cell_credit"] = cell_credit
        block["delta_t"] = delta_t
        return block

    def _update_block_state_loop_gain_from_terms(
        self,
        state: Any,
        drive_t: torch.Tensor,
        residual_t: torch.Tensor,
        primary_slope: torch.Tensor,
        cross_slope: torch.Tensor,
    ) -> None:
        a2 = reduce_mean(
            drive_t.square(),
            self.cola_rule.reduction_dims,
            keepdim=self.cola_rule.keepdim,
            eps=self.cola_rule.epsilon,
        )
        ab = reduce_mean(
            drive_t * residual_t,
            self.cola_rule.reduction_dims,
            keepdim=self.cola_rule.keepdim,
            eps=self.cola_rule.epsilon,
        )
        state.loop_a2.mul_(self.cola_rule.loop_rho).add_(a2, alpha=1.0 - self.cola_rule.loop_rho)
        state.loop_ab.mul_(self.cola_rule.loop_rho).add_(ab, alpha=1.0 - self.cola_rule.loop_rho)
        raw_loop_gain = state.loop_ab / (state.loop_a2 + self.cola_rule.epsilon)
        row_abs = torch.abs(primary_slope) + torch.abs(cross_slope)
        slope_cap = reduce_amax(
            row_abs,
            self.cola_rule.reduction_dims,
            keepdim=self.cola_rule.keepdim,
        ) + 1e-12
        safe_cap = (1.0 - self.denom_floor) / slope_cap
        cap = torch.minimum(safe_cap, torch.full_like(safe_cap, self.lambda_cap))
        state.loop_gain.copy_(torch.clamp(raw_loop_gain, min=-cap, max=cap))

    def _update_block_state_loop_gains(
        self,
        block: Dict[str, torch.Tensor],
        prev_hidden_delta: torch.Tensor | None,
        prev_cell_delta: torch.Tensor | None,
    ) -> None:
        if prev_hidden_delta is None or prev_cell_delta is None:
            return
        hidden_drive = (
            block["dh_dh_diag"] * (self.hidden_alpha_hat * prev_hidden_delta)
            + block["dh_dc_diag"] * (self.cell_alpha_hat * prev_cell_delta)
        )
        hidden_residual = self.hidden_alpha_hat * prev_hidden_delta - block["hidden_source"]
        self._update_block_state_loop_gain_from_terms(
            self.hidden_cola_state,
            hidden_drive,
            hidden_residual,
            block["dh_dh_diag"],
            block["dh_dc_diag"],
        )
        cell_drive = (
            block["dc_dh_diag"] * (self.hidden_alpha_hat * prev_hidden_delta)
            + block["dc_dc"] * (self.cell_alpha_hat * prev_cell_delta)
        )
        cell_residual = self.cell_alpha_hat * prev_cell_delta - block["cell_source"]
        self._update_block_state_loop_gain_from_terms(
            self.cell_cola_state,
            cell_drive,
            cell_residual,
            block["dc_dc"],
            block["dc_dh_diag"],
        )

    def _compute_gate_local_delta(
        self,
        step: Dict[str, torch.Tensor],
        c_prev: torch.Tensor,
        g_h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        common = step["o_t"] * (1.0 - step["tanh_c_t"].square())
        slope_i = common * step["g_t"] * step["i_t"] * (1.0 - step["i_t"])
        slope_f = common * c_prev * step["f_t"] * (1.0 - step["f_t"])
        slope_o = step["tanh_c_t"] * step["o_t"] * (1.0 - step["o_t"])
        slope_g = common * step["i_t"] * (1.0 - step["g_t"].square())
        local_source = torch.cat(
            [
                slope_i * g_h,
                slope_f * g_h,
                slope_o * g_h,
                slope_g * g_h,
            ],
            dim=0,
        )
        local_slope = torch.cat([slope_i, slope_f, slope_o, slope_g], dim=0)
        delta_t = self.cola_rule.closed_form_delta(local_source, local_slope, self.lambda_vals)
        return delta_t, local_source, local_slope

    def _compute_state_credit_delta(
        self,
        step: Dict[str, torch.Tensor],
        c_prev: torch.Tensor,
        g_h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        block = self._solve_state_block_credit(step, c_prev, g_h)
        return (
            block["delta_t"],
            block["hidden_source"],
            block["dh_dh_diag"],
            block["cell_source"],
            block["dc_dc"],
            block["hidden_credit"],
            block["cell_credit"],
        )

    def run_one_cycle_and_update_directly_noloss(
        self,
        inputs: np.ndarray | torch.Tensor,
        targets: np.ndarray | torch.Tensor,
        state_prev: np.ndarray | torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        inputs_t = to_tensor(inputs, self.device, dtype=torch.float32)
        targets_t = to_tensor(targets, self.device, dtype=torch.float32)
        state = to_tensor(state_prev, self.device, dtype=torch.float32)
        h_prev, c_prev = split_lstm_state(state, self.hidden_size)

        batch_size = int(inputs_t.shape[0])
        time_steps = int(inputs_t.shape[2])
        inv_batch = 1.0 / float(batch_size)
        weight_norm = float(time_steps)
        total_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        prev_e: torch.Tensor | None = None
        prev_g: torch.Tensor | None = None
        prev_delta: torch.Tensor | None = None
        prev_hidden_e: torch.Tensor | None = None
        prev_hidden_g: torch.Tensor | None = None
        prev_hidden_delta: torch.Tensor | None = None
        prev_cell_e: torch.Tensor | None = None
        prev_cell_g: torch.Tensor | None = None
        prev_cell_delta: torch.Tensor | None = None

        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        if step_weights is not None:
            weight_norm = max(float(step_weights.sum().item()), 1.0)

        with torch.no_grad():
            for t in range(time_steps):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                input_t = inputs_t[:, :, t].T
                target_t = targets_t[:, :, t].T
                step = _lstm_step_from_combined(
                    self.W_hh,
                    self.W_xh,
                    self.b_h,
                    self.W_hy,
                    self.b_y,
                    input_t,
                    h_prev,
                    c_prev,
                    self.hidden_size,
                )

                dL_dyhat, loss_t = self._loss_grad(step["y_hat_t"], target_t)
                if step_weights is not None:
                    dL_dyhat = dL_dyhat * step_weight
                    loss_t = loss_t * step_weight
                total_loss = total_loss + loss_t

                g_h = self.W_hy.T @ dL_dyhat
                if self.cola_variant in {"state_credit", "block_state"}:
                    block = self._solve_state_block_credit(step, c_prev, g_h)
                    delta_t = block["delta_t"]
                    hidden_source = block["hidden_source"]
                    hidden_slope = block["dh_dh_diag"]
                    cell_source = block["cell_source"]
                    cell_slope = block["dc_dc"]
                    hidden_credit = block["hidden_credit"]
                    cell_credit = block["cell_credit"]
                    self.cola_rule.update_alpha(self.hidden_cola_state, hidden_credit, prev_hidden_delta)
                    self.cola_rule.update_alpha(self.cell_cola_state, cell_credit, prev_cell_delta)
                    self._sync_gate_views_from_state_credit()
                else:
                    delta_t, local_source, local_slope = self._compute_gate_local_delta(step, c_prev, g_h)
                    self.cola_rule.update_alpha(self.cola_state, delta_t, prev_delta)

                dW_hh = (delta_t @ h_prev.T) * inv_batch
                dW_xh = (delta_t @ input_t.T) * inv_batch
                db_h = torch.mean(delta_t, dim=1, keepdim=True)
                dW_hy = (dL_dyhat @ step["h_t"].T) * inv_batch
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

                if self.cola_variant == "state_credit":
                    self.cola_rule.update_loop_gain_residual(
                        self.hidden_cola_state,
                        hidden_source,
                        hidden_slope,
                        prev_hidden_e,
                        prev_hidden_g,
                    )
                    self.cola_rule.update_loop_gain_residual(
                        self.cell_cola_state,
                        cell_source,
                        cell_slope,
                        prev_cell_e,
                        prev_cell_g,
                    )
                    self._sync_gate_views_from_state_credit()
                    prev_hidden_e = hidden_source.detach()
                    prev_hidden_g = hidden_slope.detach()
                    prev_hidden_delta = hidden_credit.detach()
                    prev_cell_e = cell_source.detach()
                    prev_cell_g = cell_slope.detach()
                    prev_cell_delta = cell_credit.detach()
                elif self.cola_variant == "block_state":
                    self._update_block_state_loop_gains(block, prev_hidden_delta, prev_cell_delta)
                    self._sync_gate_views_from_state_credit()
                    prev_hidden_e = hidden_source.detach()
                    prev_hidden_g = hidden_slope.detach()
                    prev_hidden_delta = hidden_credit.detach()
                    prev_cell_e = cell_source.detach()
                    prev_cell_g = cell_slope.detach()
                    prev_cell_delta = cell_credit.detach()
                else:
                    self.cola_rule.update_loop_gain_residual(
                        self.cola_state,
                        local_source,
                        local_slope,
                        prev_e,
                        prev_g,
                    )
                    prev_e = local_source.detach()
                    prev_g = local_slope.detach()
                    prev_delta = delta_t.detach()
                h_prev = step["h_t"]
                c_prev = step["c_t"]

        return float(total_loss.item()) / max(weight_norm, 1.0), combine_lstm_state(h_prev, c_prev)

    def run_one_cycle_and_update_directly_cuda_graph(
        self,
        inputs: np.ndarray | torch.Tensor,
        targets: np.ndarray | torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        state = self.get_zero_recurrent_state(int(to_tensor(inputs, self.device, dtype=torch.float32).shape[0]))
        return self.run_one_cycle_and_update_directly_noloss(inputs, targets, state)


TorchLocalRuleLSTM = TorchCOLALSTM


class TorchBPTTLSTM(torch.nn.Module):
    """Manual LSTM baseline that mirrors the existing tanh-RNN BPTT API."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        eta: float = 1e-3,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        tbptt_steps: int | None = None,
        time_normalization: bool = True,
        seed: int | None = None,
        device: torch.device | str | None = None,
        runtime_opt: str = "none",
    ) -> None:
        super().__init__()
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.recurrent_kind = "lstm"
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.recurrent_state_size = int(hidden_size) * 2
        self.eta = float(eta)
        self.loss_mode = str(loss_mode)
        self.max_grad_norm = float(max_grad_norm)
        self.tbptt_steps = None if tbptt_steps is None else int(tbptt_steps)
        self.time_normalization = bool(time_normalization)
        self.runtime_opt = "none"
        self.step_weights: torch.Tensor | None = None

        input_scale = min(0.1, 1.0 / math.sqrt(max(1, input_size)))
        self.W_xh = torch.nn.Parameter(
            to_tensor(
                rng.standard_normal((4 * hidden_size, input_size)).astype(np.float32) * input_scale,
                self.device,
            )
        )
        self.W_hh = torch.nn.Parameter(
            to_tensor(
                rng.standard_normal((4 * hidden_size, hidden_size)).astype(np.float32) / math.sqrt(max(1, hidden_size)),
                self.device,
            )
        )
        bias = torch.zeros((4 * hidden_size, 1), dtype=torch.float32, device=self.device)
        bias[hidden_size : 2 * hidden_size] = 1.0
        self.b_h = torch.nn.Parameter(bias)
        self.W_hy = torch.nn.Parameter(
            to_tensor(
                rng.standard_normal((output_size, hidden_size)).astype(np.float32) * 0.1,
                self.device,
            )
        )
        self.b_y = torch.nn.Parameter(torch.zeros((output_size, 1), dtype=torch.float32, device=self.device))
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.eta)

    def reset_optimizer(self) -> None:
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.eta)

    def reset_state_buffers(self) -> None:
        return

    def get_zero_recurrent_state(self, batch_size: int) -> torch.Tensor:
        return torch.zeros((self.recurrent_state_size, int(batch_size)), dtype=torch.float32, device=self.device)

    def get_zero_hidden_state(self, batch_size: int) -> torch.Tensor:
        return self.get_zero_recurrent_state(batch_size)

    def _snapshot_exact_state(self) -> Dict[str, torch.Tensor]:
        return {
            "W_hh": self.W_hh.detach().clone(),
            "W_xh": self.W_xh.detach().clone(),
            "b_h": self.b_h.detach().clone(),
            "W_hy": self.W_hy.detach().clone(),
            "b_y": self.b_y.detach().clone(),
        }

    def _restore_exact_state(self, snapshot: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.W_hh.copy_(snapshot["W_hh"])
            self.W_xh.copy_(snapshot["W_xh"])
            self.b_h.copy_(snapshot["b_h"])
            self.W_hy.copy_(snapshot["W_hy"])
            self.b_y.copy_(snapshot["b_y"])
        self.reset_optimizer()

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        std_dev = float(g) / math.sqrt(max(1, self.hidden_size))
        new_w_hh = to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * std_dev,
            self.device,
        )
        with torch.no_grad():
            self.W_hh.copy_(new_w_hh)

    def calculate_lyapunov_exponent(self, driver_input: np.ndarray | torch.Tensor) -> float:
        return calculate_lstm_lyapunov_exponent(self, driver_input)

    def forward_step(self, input_t: torch.Tensor, state_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = split_lstm_state(state_prev, self.hidden_size)
        step = _lstm_step_from_combined(
            self.W_hh,
            self.W_xh,
            self.b_h,
            self.W_hy,
            self.b_y,
            input_t,
            h_prev,
            c_prev,
            self.hidden_size,
        )
        return step["y_hat_t"], combine_lstm_state(step["h_t"], step["c_t"])

    def _loss_t(self, y_hat_t: torch.Tensor, y_true_t: torch.Tensor) -> torch.Tensor:
        if self.loss_mode == "ce":
            log_probs = torch.log_softmax(y_hat_t, dim=0)
            return -(y_true_t * log_probs).sum(dim=0).mean()
        error = y_hat_t - y_true_t
        return 0.5 * torch.sum(error**2, dim=0).mean()

    def _clip_parameter_grads_(self, max_norm: float) -> None:
        if max_norm <= 0:
            return
        grads = [param.grad for param in self.parameters() if param.grad is not None]
        if not grads:
            return
        total_norm_sq = torch.zeros((), dtype=torch.float32, device=self.device)
        for grad in grads:
            total_norm_sq = total_norm_sq + torch.sum(grad.detach() ** 2)
        total_norm = torch.sqrt(total_norm_sq)
        scale = torch.clamp(float(max_norm) / (total_norm + 1e-8), max=1.0)
        for grad in grads:
            grad.mul_(scale)

    def _train_batch_full_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        state_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        time_steps = int(inputs.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        self.optimizer.zero_grad(set_to_none=False)
        total_loss = torch.zeros((), device=self.device)
        state = state_prev
        for t in range(time_steps):
            step_weight = step_weights[t] if step_weights is not None else 1.0
            y_hat_t, state = self.forward_step(inputs[:, :, t].T, state)
            loss_t = self._loss_t(y_hat_t, targets[:, :, t].T)
            if step_weights is not None:
                loss_t = loss_t * step_weight
            total_loss = total_loss + loss_t

        loss_scale = weight_norm if self.time_normalization else 1.0
        scaled_loss = total_loss / max(loss_scale, 1.0)
        scaled_loss.backward()
        if self.max_grad_norm > 0:
            clip_norm = self.max_grad_norm
            if not self.time_normalization:
                clip_norm = self.max_grad_norm * math.sqrt(weight_norm)
            self._clip_parameter_grads_(clip_norm)
        self.optimizer.step()
        return scaled_loss.detach(), state.detach()

    def _train_batch_tbptt_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        state_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        time_steps = int(inputs.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        tbptt_steps = int(self.tbptt_steps or 0)
        total_loss = torch.zeros((), device=self.device)
        state = state_prev
        for start in range(0, time_steps, tbptt_steps):
            self.optimizer.zero_grad(set_to_none=False)
            chunk_loss = torch.zeros((), device=self.device)
            end = min(time_steps, start + tbptt_steps)
            for t in range(start, end):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                y_hat_t, state = self.forward_step(inputs[:, :, t].T, state)
                loss_t = self._loss_t(y_hat_t, targets[:, :, t].T)
                if step_weights is not None:
                    loss_t = loss_t * step_weight
                chunk_loss = chunk_loss + loss_t

            if self.time_normalization:
                if step_weights is not None:
                    chunk_scale = float(step_weights[start:end].sum().item())
                else:
                    chunk_scale = float(end - start)
                chunk_scale = max(chunk_scale, 1.0)
                chunk_loss_scale = chunk_scale
                chunk_clip_scale = chunk_scale
            else:
                chunk_loss_scale = 1.0
                if step_weights is not None:
                    chunk_clip_scale = float(step_weights[start:end].sum().item())
                else:
                    chunk_clip_scale = float(end - start)
                chunk_clip_scale = max(chunk_clip_scale, 1.0)

            scaled_chunk_loss = chunk_loss / max(chunk_loss_scale, 1.0)
            scaled_chunk_loss.backward()
            if self.max_grad_norm > 0:
                clip_norm = self.max_grad_norm
                if not self.time_normalization:
                    clip_norm = self.max_grad_norm * math.sqrt(chunk_clip_scale)
                self._clip_parameter_grads_(clip_norm)
            self.optimizer.step()
            total_loss = total_loss + chunk_loss.detach()
            state = state.detach()

        avg_loss_scale = weight_norm if self.time_normalization else 1.0
        avg_loss = total_loss / max(avg_loss_scale, 1.0)
        return avg_loss, state.detach()

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        state_prev_batch: np.ndarray | torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        state_prev = to_tensor(state_prev_batch, self.device, dtype=torch.float32)
        time_steps = int(inputs.shape[2])
        tbptt_steps = 0 if self.tbptt_steps is None else int(self.tbptt_steps)
        if 0 < tbptt_steps < time_steps:
            avg_loss, state = self._train_batch_tbptt_core(inputs, targets, state_prev)
        else:
            avg_loss, state = self._train_batch_full_core(inputs, targets, state_prev)
        return float(avg_loss.item()), state

    def forward_cycle(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        state_prev_cycle: np.ndarray | torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        state = to_tensor(state_prev_cycle, self.device, dtype=torch.float32)
        outputs: List[torch.Tensor] = []
        with torch.no_grad():
            for t in range(inputs.shape[2]):
                y_hat_t, state = self.forward_step(inputs[:, :, t].T, state)
                outputs.append(y_hat_t)
        return outputs, state

