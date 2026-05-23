"""Task-facing autodiff COLA models built on top of the generic wrapper."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .autodiff import COLALayerWrapper, COLAStepOutput, COLATargetSpec
from .optimizer import COLAOptimizer


def _classification_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if target.ndim == 1 or target.dtype in (torch.int32, torch.int64, torch.long):
        return F.cross_entropy(logits, target.long())
    log_probs = torch.log_softmax(logits, dim=1)
    return -(target * log_probs).sum(dim=1).mean()


def _mse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    error = prediction - target
    return 0.5 * torch.sum(error.square(), dim=1).mean()


def _split_lstm_state_column_major(state: torch.Tensor, hidden_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = state[:hidden_size]
    cell = state[hidden_size:]
    return hidden, cell


def _combine_lstm_state_column_major(hidden: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    return torch.cat([hidden, cell], dim=0)


def _calculate_lstm_lyapunov_exponent(
    model: Any,
    driver_input: np.ndarray | torch.Tensor,
    *,
    min_steps: int = 50,
) -> float:
    """QR finite-time LE for the coupled LSTM state [h_t, c_t].

    The recurrent Jacobian is d[h_t, c_t] / d[h_{t-1}, c_{t-1}], not only
    d h_t / d h_{t-1}. Including the cell-state block is required for the LE
    to reflect the memory transport path used by the LSTM.
    """

    hidden_size = int(model.hidden_size)
    state_size = hidden_size * 2
    device = torch.device(getattr(model, "device", "cpu"))

    w_hh = model.block.W_hh.detach().to(device=device, dtype=torch.float64)
    w_xh = model.block.W_xh.detach().to(device=device, dtype=torch.float64)
    b_h = model.block.b_h.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)

    hidden = torch.zeros((hidden_size, 1), dtype=torch.float64, device=device)
    cell = torch.zeros((hidden_size, 1), dtype=torch.float64, device=device)
    q_mat = torch.eye(state_size, dtype=torch.float64, device=device)
    log_diag_sum = torch.zeros((state_size,), dtype=torch.float64, device=device)

    driver = torch.as_tensor(driver_input, dtype=torch.float64, device=device)
    if driver.ndim == 3:
        driver = driver[0]
    if driver.ndim == 1:
        driver = driver[:, None]
    if driver.shape[0] != int(model.input_size) and driver.shape[-1] == int(model.input_size):
        driver = driver.T
    time_steps = int(driver.shape[1])
    if time_steps <= 0:
        return float("nan")
    if time_steps < int(min_steps):
        repeat = int(math.ceil(int(min_steps) / max(time_steps, 1)))
        driver = driver.repeat(1, repeat)
        time_steps = int(driver.shape[1])

    w_hi, w_hf, w_ho, w_hg = torch.split(w_hh, hidden_size, dim=0)
    for step_idx in range(time_steps):
        input_t = driver[:, step_idx].reshape(-1, 1)
        gates = w_hh @ hidden + w_xh @ input_t + b_h
        a_i, a_f, a_o, a_g = torch.split(gates, hidden_size, dim=0)

        i_t = torch.sigmoid(a_i).flatten()
        f_t = torch.sigmoid(a_f).flatten()
        o_t = torch.sigmoid(a_o).flatten()
        g_t = torch.tanh(a_g).flatten()
        cell_prev = cell.flatten()

        cell_t = f_t * cell_prev + i_t * g_t
        tanh_cell = torch.tanh(cell_t)
        hidden_t = o_t * tanh_cell

        dc_dh = (
            (g_t * i_t * (1.0 - i_t))[:, None] * w_hi
            + (cell_prev * f_t * (1.0 - f_t))[:, None] * w_hf
            + (i_t * (1.0 - g_t.square()))[:, None] * w_hg
        )
        dc_dc = torch.diag(f_t)
        dh_dh = (
            (tanh_cell * o_t * (1.0 - o_t))[:, None] * w_ho
            + (o_t * (1.0 - tanh_cell.square()))[:, None] * dc_dh
        )
        dh_dc = torch.diag(o_t * (1.0 - tanh_cell.square()) * f_t)
        jacobian = torch.cat(
            [
                torch.cat([dh_dh, dh_dc], dim=1),
                torch.cat([dc_dh, dc_dc], dim=1),
            ],
            dim=0,
        )
        z_mat = jacobian @ q_mat
        try:
            q_mat, r_mat = torch.linalg.qr(z_mat)
        except RuntimeError:
            return float("nan")
        log_diag_sum = log_diag_sum + torch.log(torch.clamp(torch.abs(torch.diag(r_mat)), min=1e-12))
        hidden = hidden_t.reshape(-1, 1)
        cell = cell_t.reshape(-1, 1)
    return float(torch.max(log_diag_sum / max(time_steps, 1)).item())


class _ManualLinearHead(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        seed: int | None,
        device: torch.device,
        bias_column: bool,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        weight = rng.standard_normal((output_size, input_size)).astype(np.float32) * 0.1
        self.W_hy = nn.Parameter(torch.as_tensor(weight, dtype=torch.float32, device=device))
        if bias_column:
            bias = torch.zeros((output_size, 1), dtype=torch.float32, device=device)
        else:
            bias = torch.zeros((output_size,), dtype=torch.float32, device=device)
        self.b_y = nn.Parameter(bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.b_y.ndim == 2:
            return hidden @ self.W_hy.T + self.b_y.squeeze(1)
        return hidden @ self.W_hy.T + self.b_y


class _AutoDiffTanhRNNBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        seed: int | None,
        device: torch.device,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        input_scale = min(0.1, 1.0 / math.sqrt(max(1, input_size)))
        w_xh = rng.standard_normal((hidden_size, input_size)).astype(np.float32) * input_scale
        w_hh = rng.standard_normal((hidden_size, hidden_size)).astype(np.float32)
        self.W_xh = nn.Parameter(torch.as_tensor(w_xh, dtype=torch.float32, device=device))
        self.W_hh = nn.Parameter(torch.as_tensor(w_hh, dtype=torch.float32, device=device))
        self.b_h = nn.Parameter(torch.zeros((hidden_size, 1), dtype=torch.float32, device=device))

    def zero_state(self, batch_size: int, *, device: torch.device | None = None) -> torch.Tensor:
        target_device = self.W_hh.device if device is None else torch.device(device)
        return torch.zeros((int(batch_size), self.W_hh.shape[0]), dtype=torch.float32, device=target_device)

    def forward(self, input_t: torch.Tensor, state: torch.Tensor | None = None) -> COLAStepOutput:
        if state is None:
            state = self.zero_state(int(input_t.shape[0]), device=input_t.device)
        preactivation = F.linear(input_t, self.W_xh, self.b_h.squeeze(1)) + F.linear(state, self.W_hh)
        hidden = torch.tanh(preactivation)
        return COLAStepOutput(
            output=hidden,
            next_state=hidden,
            tensors={
                "state": preactivation,
                "activation": hidden,
                "hidden": hidden,
                "preactivation": preactivation,
                "previous_hidden": state,
            },
        )


class TorchAutoDiffCOLARNN(nn.Module):
    """Online COLA learner driven purely by per-step autodiff signals."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        eta: float = 1e-3,
        lambda_window: int = 50,
        alpha_rho: float = 0.995,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        seed: int | None = None,
        device: torch.device | str | None = None,
        runtime_opt: str = "none",
    ) -> None:
        super().__init__()
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        self.device = torch.device("cpu" if device is None else device)
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.loss_mode = str(loss_mode)
        self.max_grad_norm = float(max_grad_norm)
        self.cola_impl = "autodiff"
        self.online_updates_per_step = True
        self.step_weights: torch.Tensor | None = None
        self.runtime_opt = "none"
        self.requested_runtime_opt = str(runtime_opt).strip().lower()

        self._alpha_rho = float(alpha_rho)
        self._lambda_window = max(2, int(lambda_window))
        self._lambda_rho = (self._lambda_window - 1) / self._lambda_window
        self._lambda_cap = 0.99
        self._denom_floor = 1e-3

        self.block = _AutoDiffTanhRNNBlock(
            self.input_size,
            self.hidden_size,
            seed=seed,
            device=self.device,
        ).to(self.device)
        self.readout = _ManualLinearHead(
            self.hidden_size,
            self.output_size,
            seed=seed,
            device=self.device,
            bias_column=True,
        ).to(self.device)
        self.wrapper = COLALayerWrapper(
            self.block,
            target_specs=[
                COLATargetSpec(
                    name="hidden",
                    state="state",
                    activation="activation",
                    alpha_rho=self.alpha_rho,
                    mu_rho=self.lambda_rho,
                    mu_cap=self.lambda_cap,
                    denom_floor=self.denom_floor,
                )
            ],
            local_head=self.readout,
            loss_fn=self._loss_fn,
            detach_recurrent_state=True,
        ).to(self.device)
        self.optimizer = COLAOptimizer(
            core_params=list(self.block.parameters()),
            replay_params=list(self.readout.parameters()),
            lr=self.eta,
            update_mode="sgd",
        )
        self._zero_hidden_cache: dict[int, torch.Tensor] = {}
        self.last_train_metrics: dict[str, float] = {}
        self.reset_learning_state()

    @property
    def alpha_rho(self) -> float:
        return self._alpha_rho

    @property
    def W_hh(self) -> torch.Tensor:
        return self.block.W_hh

    @property
    def W_xh(self) -> torch.Tensor:
        return self.block.W_xh

    @property
    def b_h(self) -> torch.Tensor:
        return self.block.b_h

    @property
    def W_hy(self) -> torch.Tensor:
        return self.readout.W_hy

    @property
    def b_y(self) -> torch.Tensor:
        return self.readout.b_y

    @property
    def lambda_window(self) -> int:
        return self._lambda_window

    @property
    def lambda_rho(self) -> float:
        return self._lambda_rho

    @property
    def lambda_cap(self) -> float:
        return self._lambda_cap

    @property
    def denom_floor(self) -> float:
        return self._denom_floor

    def _sync_rule_hparams(self) -> None:
        if not self.wrapper.target_specs:
            return
        spec = self.wrapper.target_specs[0]
        spec.alpha_rho = float(self.alpha_rho)
        spec.mu_rho = float(self.lambda_rho)
        spec.mu_cap = float(self.lambda_cap)
        spec.denom_floor = float(self.denom_floor)
        rule = self.wrapper._rules[spec.name] if spec.name in self.wrapper._rules else None
        if rule is not None:
            rule.alpha_rho = float(self.alpha_rho)
            rule.loop_rho = float(self.lambda_rho)
            rule.loop_cap = float(self.lambda_cap)
            rule.denom_floor = float(self.denom_floor)

    def _bind_runtime_stats(self) -> None:
        target_state = self.wrapper.runtime_state.targets.get("hidden")
        if target_state is None:
            self.alpha_num = torch.zeros((self.hidden_size,), dtype=torch.float32, device=self.device)
            self.alpha_den = self.alpha_num
            self.alpha_hat = self.alpha_num
            self.S_A2 = self.alpha_num
            self.S_AB = self.alpha_num
            self.lambda_vals = self.alpha_num
            return
        cola_state = target_state.cola_state
        self.alpha_num = cola_state.alpha_num
        self.alpha_den = cola_state.alpha_den
        self.alpha_hat = cola_state.alpha_hat
        self.S_A2 = cola_state.loop_a2
        self.S_AB = cola_state.loop_ab
        self.lambda_vals = cola_state.loop_gain

    def _prime_runtime_state(self) -> None:
        runtime_state = self.wrapper.build_runtime_state()
        fake_state = torch.zeros((1, self.hidden_size), dtype=torch.float32, device=self.device)
        fake_output = COLAStepOutput(
            output=fake_state,
            next_state=fake_state,
            tensors={"state": fake_state, "activation": fake_state},
        )
        self.wrapper._ensure_target_state(self.wrapper.target_specs[0], fake_output, runtime_state)
        self.wrapper.runtime_state = runtime_state
        self._sync_rule_hparams()
        self._bind_runtime_stats()

    def reset_optimizer(self) -> None:
        self.optimizer = COLAOptimizer(
            core_params=list(self.block.parameters()),
            replay_params=list(self.readout.parameters()),
            lr=self.eta,
            update_mode="sgd",
        )

    def reset_state_buffers(self) -> None:
        self._zero_hidden_cache = {}
        self.wrapper.runtime_state.recurrent_state = None

    def reset_learning_state(self) -> None:
        self._prime_runtime_state()
        self._clear_sequence_state()
        self.last_train_metrics = {}

    def _clear_sequence_state(self) -> None:
        self.wrapper.runtime_state.recurrent_state = None
        self.wrapper.runtime_state.step = 0
        for target in self.wrapper.runtime_state.targets.values():
            target.prev_delta = None
            target.prev_feedback = None
            target.prev_slope = None

    def _begin_sequence(self, initial_state: torch.Tensor | None) -> None:
        self._clear_sequence_state()
        if initial_state is not None:
            self.wrapper.runtime_state.recurrent_state = initial_state.detach()

    def get_zero_recurrent_state(self, batch_size: int) -> torch.Tensor:
        batch_size = int(batch_size)
        hidden = self._zero_hidden_cache.get(batch_size)
        if hidden is None or hidden.device != self.device:
            hidden = self.block.zero_state(batch_size, device=self.device)
            self._zero_hidden_cache[batch_size] = hidden
        else:
            hidden.zero_()
        return hidden

    def get_zero_hidden_state(self, batch_size: int) -> torch.Tensor:
        return self.get_zero_recurrent_state(batch_size)

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        std_dev = float(g) / math.sqrt(max(1, self.hidden_size))
        w_hh = rng.standard_normal(tuple(self.block.W_hh.shape)).astype(np.float32) * std_dev
        with torch.no_grad():
            self.block.W_hh.copy_(torch.as_tensor(w_hh, dtype=torch.float32, device=self.device))

    def extract_params_np(self) -> dict[str, np.ndarray]:
        return {
            "W_hh": self.block.W_hh.detach().cpu().numpy().copy(),
            "W_xh": self.block.W_xh.detach().cpu().numpy().copy(),
            "b_h": self.block.b_h.detach().cpu().numpy().copy(),
            "W_hy": self.readout.W_hy.detach().cpu().numpy().copy(),
            "b_y": self.readout.b_y.detach().cpu().numpy().copy(),
        }

    def load_params_np(self, params: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            self.block.W_hh.copy_(torch.as_tensor(params["W_hh"], dtype=torch.float32, device=self.device))
            self.block.W_xh.copy_(torch.as_tensor(params["W_xh"], dtype=torch.float32, device=self.device))
            self.block.b_h.copy_(torch.as_tensor(params["b_h"], dtype=torch.float32, device=self.device))
            self.readout.W_hy.copy_(torch.as_tensor(params["W_hy"], dtype=torch.float32, device=self.device))
            self.readout.b_y.copy_(torch.as_tensor(params["b_y"], dtype=torch.float32, device=self.device))

    def calculate_lyapunov_exponent(self, driver_input: np.ndarray | torch.Tensor) -> float:
        """Estimate lambda_max with the QR product in main.tex Eq. (Jacobian)."""

        w_hh = self.block.W_hh.detach().to(dtype=torch.float64)
        w_xh = self.block.W_xh.detach().to(dtype=torch.float64)
        b_h = self.block.b_h.detach().to(dtype=torch.float64).reshape(-1, 1)
        driver = torch.as_tensor(driver_input, dtype=torch.float64, device=self.device)
        if driver.ndim == 3:
            driver = driver[0]
        if driver.ndim == 1:
            driver = driver[:, None]
        if driver.shape[0] != self.input_size and driver.shape[-1] == self.input_size:
            driver = driver.T
        time_steps = int(driver.shape[1])
        if time_steps <= 0:
            return float("nan")
        if time_steps < 50:
            repeat = int(math.ceil(50 / max(time_steps, 1)))
            driver = driver.repeat(1, repeat)
            time_steps = int(driver.shape[1])

        hidden = torch.zeros((self.hidden_size, 1), dtype=torch.float64, device=self.device)
        q_mat = torch.eye(self.hidden_size, dtype=torch.float64, device=self.device)
        log_diag_sum = torch.zeros((self.hidden_size,), dtype=torch.float64, device=self.device)
        for step_idx in range(time_steps):
            input_t = driver[:, step_idx].reshape(-1, 1)
            preactivation = w_hh @ hidden + w_xh @ input_t + b_h
            hidden = torch.tanh(preactivation)
            slope = (1.0 - hidden.square()).flatten()
            jacobian = slope[:, None] * w_hh
            z_mat = jacobian @ q_mat
            try:
                q_mat, r_mat = torch.linalg.qr(z_mat)
            except RuntimeError:
                return float("nan")
            log_diag_sum = log_diag_sum + torch.log(torch.clamp(torch.abs(torch.diag(r_mat)), min=1e-12))
        return float(torch.max(log_diag_sum / max(time_steps, 1)).item())

    def _loss_fn(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_mode == "ce":
            return _classification_loss(logits, target)
        return _mse_loss(logits, target)

    def _weighted_objective(self, step_weight: float):
        weight = float(step_weight)

        def objective(step_output: COLAStepOutput, target: torch.Tensor) -> torch.Tensor:
            logits = self.readout(step_output.output)
            loss = self._loss_fn(logits, target)
            if weight != 1.0:
                loss = loss * weight
            return loss

        return objective

    def _normalize_recurrent_state(
        self,
        state: np.ndarray | torch.Tensor | None,
        batch_size: int,
    ) -> torch.Tensor | None:
        if state is None:
            return None
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if state_t.ndim != 2:
            raise ValueError(f"Expected recurrent state with ndim=2, got shape={tuple(state_t.shape)}")
        if state_t.shape == (self.hidden_size, batch_size):
            state_t = state_t.T
        if state_t.shape != (batch_size, self.hidden_size):
            raise ValueError(
                f"Invalid recurrent state shape {tuple(state_t.shape)} for batch={batch_size}, hidden={self.hidden_size}"
            )
        return state_t

    def _run_cycle_core(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | None,
        *,
        return_loss: bool,
    ) -> tuple[float | None, torch.Tensor]:
        inputs = torch.as_tensor(inputs_cycle, dtype=torch.float32, device=self.device)
        targets = torch.as_tensor(targets_cycle, dtype=torch.float32, device=self.device)
        batch_size = int(inputs.shape[0])
        time_steps = int(inputs.shape[2])
        h_prev = self._normalize_recurrent_state(h_prev_cycle, batch_size)
        if h_prev is None:
            h_prev = self.get_zero_recurrent_state(batch_size)
        self._begin_sequence(h_prev)
        self._sync_rule_hparams()

        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = torch.as_tensor(step_weights, dtype=torch.float32, device=self.device)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        total_local_loss = 0.0
        total_proxy_loss = 0.0
        total_replay_loss = 0.0
        total_alpha = 0.0
        total_mu = 0.0
        total_mu_used = 0.0
        total_delta = 0.0
        total_slope = 0.0
        total_margin = 0.0
        steps_seen = 0

        for step_idx in range(time_steps):
            step_weight = float(step_weights[step_idx].item()) if step_weights is not None else 1.0
            objective = self._weighted_objective(step_weight)
            result = self.optimizer.online_step(
                self.wrapper,
                inputs[:, :, step_idx],
                runtime_state=self.wrapper.runtime_state,
                target=targets[:, :, step_idx],
                local_objective=objective,
                replay_objective=objective,
                core_params=list(self.block.parameters()),
                replay_params=list(self.readout.parameters()),
                assign_grads=True,
                zero_grad=True,
                clip_grad_norm=self.max_grad_norm,
            )
            target_result = result.target_results["hidden"]
            total_local_loss += float(result.local_loss.item())
            total_proxy_loss += float(result.proxy_loss.item())
            if result.replay_loss is not None:
                total_replay_loss += float(result.replay_loss.item())
            total_alpha += float(target_result.alpha.mean().item())
            total_mu += float(target_result.loop_gain.mean().item())
            total_mu_used += float(target_result.loop_gain_used.mean().item())
            total_delta += float(target_result.delta.abs().mean().item())
            total_slope += float(target_result.local_slope.abs().mean().item())
            margin = 1.0 - torch.max(torch.abs(target_result.loop_gain_used * target_result.local_slope))
            total_margin += float(margin.item())
            steps_seen += 1

        self._bind_runtime_stats()
        denom = max(weight_norm, 1.0)
        self.last_train_metrics = {
            "local_loss": total_local_loss / denom,
            "proxy_loss": total_proxy_loss / denom,
            "replay_loss": total_replay_loss / denom,
            "alpha_mean": total_alpha / max(steps_seen, 1),
            "mu_mean": total_mu / max(steps_seen, 1),
            "mu_used_mean": total_mu_used / max(steps_seen, 1),
            "delta_abs_mean": total_delta / max(steps_seen, 1),
            "slope_abs_mean": total_slope / max(steps_seen, 1),
            "stability_margin": total_margin / max(steps_seen, 1),
        }
        next_state = self.wrapper.runtime_state.recurrent_state
        if next_state is None:
            next_state = self.get_zero_recurrent_state(batch_size)
        if not return_loss:
            return None, next_state.detach()
        return total_local_loss / denom, next_state.detach()

    def run_one_cycle_and_update_directly(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | None,
    ) -> tuple[float, torch.Tensor]:
        loss_out, h_out = self._run_cycle_core(inputs_cycle, targets_cycle, h_prev_cycle, return_loss=True)
        return float(0.0 if loss_out is None else loss_out), h_out

    def run_one_cycle_and_update_directly_noloss(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | None,
    ) -> torch.Tensor:
        _, h_out = self._run_cycle_core(inputs_cycle, targets_cycle, h_prev_cycle, return_loss=False)
        return h_out

    def forward_cycle(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        inputs = torch.as_tensor(inputs_cycle, dtype=torch.float32, device=self.device)
        batch_size = int(inputs.shape[0])
        h_state = self._normalize_recurrent_state(h_prev_cycle, batch_size)
        if h_state is None:
            h_state = self.get_zero_recurrent_state(batch_size)
        outputs: list[torch.Tensor] = []
        with torch.no_grad():
            for step_idx in range(int(inputs.shape[2])):
                step_output = self.block(inputs[:, :, step_idx], h_state)
                h_state = step_output.next_state
                logits = self.readout(step_output.output)
                outputs.append(logits.T)
        return outputs, h_state.detach()


class _AutoDiffLSTMBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        seed: int | None,
        device: torch.device,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        input_scale = min(0.1, 1.0 / math.sqrt(max(1, input_size)))
        w_xh = rng.standard_normal((4 * hidden_size, input_size)).astype(np.float32) * input_scale
        w_hh = rng.standard_normal((4 * hidden_size, hidden_size)).astype(np.float32) / math.sqrt(max(1, hidden_size))
        self.W_xh = nn.Parameter(torch.as_tensor(w_xh, dtype=torch.float32, device=device))
        self.W_hh = nn.Parameter(torch.as_tensor(w_hh, dtype=torch.float32, device=device))
        bias = torch.zeros((4 * hidden_size, 1), dtype=torch.float32, device=device)
        bias[hidden_size : 2 * hidden_size] = 1.0
        self.b_h = nn.Parameter(bias)
        self.hidden_size = int(hidden_size)

    def zero_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_device = self.W_hh.device if device is None else torch.device(device)
        hidden = torch.zeros((int(batch_size), self.hidden_size), dtype=torch.float32, device=target_device)
        cell = torch.zeros((int(batch_size), self.hidden_size), dtype=torch.float32, device=target_device)
        return hidden, cell

    def forward(
        self,
        input_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> COLAStepOutput:
        if state is None:
            hidden_prev, cell_prev = self.zero_state(int(input_t.shape[0]), device=input_t.device)
        else:
            hidden_prev, cell_prev = state
        gates = F.linear(input_t, self.W_xh, self.b_h.squeeze(1)) + F.linear(hidden_prev, self.W_hh)
        a_i, a_f, a_o, a_g = gates.chunk(4, dim=-1)
        input_gate = torch.sigmoid(a_i)
        forget_gate = torch.sigmoid(a_f)
        output_gate = torch.sigmoid(a_o)
        candidate = torch.tanh(a_g)
        cell = forget_gate * cell_prev + input_gate * candidate
        tanh_cell = torch.tanh(cell)
        hidden = output_gate * tanh_cell
        return COLAStepOutput(
            output=hidden,
            next_state=(hidden, cell),
            tensors={
                "state": cell,
                "activation": hidden,
                "hidden": hidden,
                "hidden_state": hidden,
                "cell": cell,
                "cell_state": cell,
                "tanh_cell": tanh_cell,
                "gates": gates,
                "input_gate": input_gate,
                "forget_gate": forget_gate,
                "output_gate": output_gate,
                "candidate": candidate,
                "previous_hidden": hidden_prev,
                "previous_cell": cell_prev,
                "input_preact": a_i,
                "forget_preact": a_f,
                "output_preact": a_o,
                "candidate_preact": a_g,
            },
        )


class TorchAutoDiffCOLALSTM(nn.Module):
    """Online COLA learner for LSTM recurrence driven by per-step autodiff signals."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        eta: float = 1e-3,
        lambda_window: int = 50,
        alpha_rho: float = 0.995,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        seed: int | None = None,
        device: torch.device | str | None = None,
        runtime_opt: str = "none",
    ) -> None:
        super().__init__()
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        self.device = torch.device("cpu" if device is None else device)
        self.recurrent_kind = "lstm"
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.recurrent_state_size = self.hidden_size * 2
        self.eta = float(eta)
        self.loss_mode = str(loss_mode)
        self.max_grad_norm = float(max_grad_norm)
        self.cola_impl = "autodiff"
        self.online_updates_per_step = True
        self.step_weights: torch.Tensor | None = None
        self.runtime_opt = "none"
        self.requested_runtime_opt = str(runtime_opt).strip().lower()

        self._alpha_rho = float(alpha_rho)
        self._lambda_window = max(2, int(lambda_window))
        self._lambda_rho = (self._lambda_window - 1) / self._lambda_window
        self._lambda_cap = 0.99
        self._denom_floor = 1e-3

        self.block = _AutoDiffLSTMBlock(
            self.input_size,
            self.hidden_size,
            seed=seed,
            device=self.device,
        ).to(self.device)
        self.readout = _ManualLinearHead(
            self.hidden_size,
            self.output_size,
            seed=seed,
            device=self.device,
            bias_column=True,
        ).to(self.device)
        self.wrapper = COLALayerWrapper(
            self.block,
            target_specs=[
                COLATargetSpec(
                    name="hidden",
                    state="cell_state",
                    activation="hidden_state",
                    proxy="cell_state",
                    alpha_rho=self.alpha_rho,
                    mu_rho=self.lambda_rho,
                    mu_cap=self.lambda_cap,
                    denom_floor=self.denom_floor,
                )
            ],
            local_head=self.readout,
            loss_fn=self._loss_fn,
            detach_recurrent_state=True,
        ).to(self.device)
        self.optimizer = COLAOptimizer(
            core_params=list(self.block.parameters()),
            replay_params=list(self.readout.parameters()),
            lr=self.eta,
            update_mode="sgd",
        )
        self._zero_hidden_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.last_train_metrics: dict[str, float] = {}
        self.reset_learning_state()

    @property
    def alpha_rho(self) -> float:
        return self._alpha_rho

    @property
    def W_hh(self) -> torch.Tensor:
        return self.block.W_hh

    @property
    def W_xh(self) -> torch.Tensor:
        return self.block.W_xh

    @property
    def b_h(self) -> torch.Tensor:
        return self.block.b_h

    @property
    def W_hy(self) -> torch.Tensor:
        return self.readout.W_hy

    @property
    def b_y(self) -> torch.Tensor:
        return self.readout.b_y

    @property
    def lambda_window(self) -> int:
        return self._lambda_window

    @property
    def lambda_rho(self) -> float:
        return self._lambda_rho

    @property
    def lambda_cap(self) -> float:
        return self._lambda_cap

    @property
    def denom_floor(self) -> float:
        return self._denom_floor

    def _sync_rule_hparams(self) -> None:
        if not self.wrapper.target_specs:
            return
        spec = self.wrapper.target_specs[0]
        spec.alpha_rho = float(self.alpha_rho)
        spec.mu_rho = float(self.lambda_rho)
        spec.mu_cap = float(self.lambda_cap)
        spec.denom_floor = float(self.denom_floor)
        rule = self.wrapper._rules[spec.name] if spec.name in self.wrapper._rules else None
        if rule is not None:
            rule.alpha_rho = float(self.alpha_rho)
            rule.loop_rho = float(self.lambda_rho)
            rule.loop_cap = float(self.lambda_cap)
            rule.denom_floor = float(self.denom_floor)

    def _bind_runtime_stats(self) -> None:
        target_state = self.wrapper.runtime_state.targets.get("hidden")
        if target_state is None:
            self.alpha_num = torch.zeros((self.hidden_size,), dtype=torch.float32, device=self.device)
            self.alpha_den = self.alpha_num
            self.alpha_hat = self.alpha_num
            self.S_A2 = self.alpha_num
            self.S_AB = self.alpha_num
            self.lambda_vals = self.alpha_num
            return
        cola_state = target_state.cola_state
        self.alpha_num = cola_state.alpha_num
        self.alpha_den = cola_state.alpha_den
        self.alpha_hat = cola_state.alpha_hat
        self.S_A2 = cola_state.loop_a2
        self.S_AB = cola_state.loop_ab
        self.lambda_vals = cola_state.loop_gain

    def _prime_runtime_state(self) -> None:
        runtime_state = self.wrapper.build_runtime_state()
        fake_hidden = torch.zeros((1, self.hidden_size), dtype=torch.float32, device=self.device)
        fake_cell = torch.zeros((1, self.hidden_size), dtype=torch.float32, device=self.device)
        fake_output = COLAStepOutput(
            output=fake_hidden,
            next_state=(fake_hidden, fake_cell),
            tensors={"state": fake_cell, "activation": fake_hidden, "cell_state": fake_cell, "hidden_state": fake_hidden},
        )
        self.wrapper._ensure_target_state(self.wrapper.target_specs[0], fake_output, runtime_state)
        self.wrapper.runtime_state = runtime_state
        self._sync_rule_hparams()
        self._bind_runtime_stats()

    def reset_optimizer(self) -> None:
        self.optimizer = COLAOptimizer(
            core_params=list(self.block.parameters()),
            replay_params=list(self.readout.parameters()),
            lr=self.eta,
            update_mode="sgd",
        )

    def reset_state_buffers(self) -> None:
        self._zero_hidden_cache = {}
        self.wrapper.runtime_state.recurrent_state = None

    def reset_learning_state(self) -> None:
        self._prime_runtime_state()
        self._clear_sequence_state()
        self.last_train_metrics = {}

    def _clear_sequence_state(self) -> None:
        self.wrapper.runtime_state.recurrent_state = None
        self.wrapper.runtime_state.step = 0
        for target in self.wrapper.runtime_state.targets.values():
            target.prev_delta = None
            target.prev_feedback = None
            target.prev_slope = None

    def _begin_sequence(
        self,
        initial_state: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        self._clear_sequence_state()
        if initial_state is not None:
            hidden, cell = initial_state
            self.wrapper.runtime_state.recurrent_state = (hidden.detach(), cell.detach())

    def get_zero_recurrent_state(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = int(batch_size)
        state = self._zero_hidden_cache.get(batch_size)
        if state is None or state[0].device != self.device:
            state = self.block.zero_state(batch_size, device=self.device)
            self._zero_hidden_cache[batch_size] = state
        else:
            state[0].zero_()
            state[1].zero_()
        return state

    def get_zero_hidden_state(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.get_zero_recurrent_state(batch_size)

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        std_dev = float(g) / math.sqrt(max(1, self.hidden_size))
        w_hh = rng.standard_normal(tuple(self.block.W_hh.shape)).astype(np.float32) * std_dev
        with torch.no_grad():
            self.block.W_hh.copy_(torch.as_tensor(w_hh, dtype=torch.float32, device=self.device))

    def extract_params_np(self) -> dict[str, np.ndarray]:
        return {
            "W_hh": self.block.W_hh.detach().cpu().numpy().copy(),
            "W_xh": self.block.W_xh.detach().cpu().numpy().copy(),
            "b_h": self.block.b_h.detach().cpu().numpy().copy(),
            "W_hy": self.readout.W_hy.detach().cpu().numpy().copy(),
            "b_y": self.readout.b_y.detach().cpu().numpy().copy(),
        }

    def load_params_np(self, params: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            self.block.W_hh.copy_(torch.as_tensor(params["W_hh"], dtype=torch.float32, device=self.device))
            self.block.W_xh.copy_(torch.as_tensor(params["W_xh"], dtype=torch.float32, device=self.device))
            self.block.b_h.copy_(torch.as_tensor(params["b_h"], dtype=torch.float32, device=self.device))
            self.readout.W_hy.copy_(torch.as_tensor(params["W_hy"], dtype=torch.float32, device=self.device))
            self.readout.b_y.copy_(torch.as_tensor(params["b_y"], dtype=torch.float32, device=self.device))

    def calculate_lyapunov_exponent(self, driver_input: np.ndarray | torch.Tensor) -> float:
        return _calculate_lstm_lyapunov_exponent(self, driver_input)

    def _loss_fn(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_mode == "ce":
            return _classification_loss(logits, target)
        return _mse_loss(logits, target)

    def _weighted_objective(self, step_weight: float):
        weight = float(step_weight)

        def objective(step_output: COLAStepOutput, target: torch.Tensor) -> torch.Tensor:
            logits = self.readout(step_output.output)
            loss = self._loss_fn(logits, target)
            if weight != 1.0:
                loss = loss * weight
            return loss

        return objective

    def _normalize_recurrent_state(
        self,
        state: np.ndarray | torch.Tensor | tuple[Any, Any] | list[Any] | None,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if state is None:
            return None
        if isinstance(state, (tuple, list)) and len(state) == 2:
            hidden = torch.as_tensor(state[0], dtype=torch.float32, device=self.device)
            cell = torch.as_tensor(state[1], dtype=torch.float32, device=self.device)
            if hidden.ndim != 2 or cell.ndim != 2:
                raise ValueError("LSTM recurrent state tensors must be 2D.")
            if hidden.shape == (self.hidden_size, batch_size):
                hidden = hidden.T
            if cell.shape == (self.hidden_size, batch_size):
                cell = cell.T
            if hidden.shape != (batch_size, self.hidden_size) or cell.shape != (batch_size, self.hidden_size):
                raise ValueError(
                    f"Invalid LSTM state shapes hidden={tuple(hidden.shape)} cell={tuple(cell.shape)} "
                    f"for batch={batch_size}, hidden={self.hidden_size}"
                )
            return hidden, cell
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if state_t.ndim == 3 and tuple(state_t.shape) == (2, batch_size, self.hidden_size):
            return state_t[0], state_t[1]
        if state_t.ndim != 2:
            raise ValueError(f"Expected LSTM recurrent state with ndim=2/3, got shape={tuple(state_t.shape)}")
        if state_t.shape == (2 * self.hidden_size, batch_size):
            hidden, cell = _split_lstm_state_column_major(state_t, self.hidden_size)
            return hidden.T, cell.T
        if state_t.shape == (batch_size, 2 * self.hidden_size):
            return state_t[:, : self.hidden_size], state_t[:, self.hidden_size :]
        raise ValueError(
            f"Invalid LSTM recurrent state shape {tuple(state_t.shape)} for batch={batch_size}, hidden={self.hidden_size}"
        )

    def _run_cycle_core(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | tuple[Any, Any] | list[Any] | None,
        *,
        return_loss: bool,
    ) -> tuple[float | None, tuple[torch.Tensor, torch.Tensor]]:
        inputs = torch.as_tensor(inputs_cycle, dtype=torch.float32, device=self.device)
        targets = torch.as_tensor(targets_cycle, dtype=torch.float32, device=self.device)
        batch_size = int(inputs.shape[0])
        time_steps = int(inputs.shape[2])
        state_prev = self._normalize_recurrent_state(h_prev_cycle, batch_size)
        if state_prev is None:
            state_prev = self.get_zero_recurrent_state(batch_size)
        self._begin_sequence(state_prev)
        self._sync_rule_hparams()

        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = torch.as_tensor(step_weights, dtype=torch.float32, device=self.device)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        total_local_loss = 0.0
        total_proxy_loss = 0.0
        total_replay_loss = 0.0
        total_alpha = 0.0
        total_mu = 0.0
        total_mu_used = 0.0
        total_delta = 0.0
        total_slope = 0.0
        total_margin = 0.0
        steps_seen = 0

        for step_idx in range(time_steps):
            step_weight = float(step_weights[step_idx].item()) if step_weights is not None else 1.0
            objective = self._weighted_objective(step_weight)
            result = self.optimizer.online_step(
                self.wrapper,
                inputs[:, :, step_idx],
                runtime_state=self.wrapper.runtime_state,
                target=targets[:, :, step_idx],
                local_objective=objective,
                replay_objective=objective,
                core_params=list(self.block.parameters()),
                replay_params=list(self.readout.parameters()),
                assign_grads=True,
                zero_grad=True,
                clip_grad_norm=self.max_grad_norm,
            )
            target_result = result.target_results["hidden"]
            total_local_loss += float(result.local_loss.item())
            total_proxy_loss += float(result.proxy_loss.item())
            if result.replay_loss is not None:
                total_replay_loss += float(result.replay_loss.item())
            total_alpha += float(target_result.alpha.mean().item())
            total_mu += float(target_result.loop_gain.mean().item())
            total_mu_used += float(target_result.loop_gain_used.mean().item())
            total_delta += float(target_result.delta.abs().mean().item())
            total_slope += float(target_result.local_slope.abs().mean().item())
            margin = 1.0 - torch.max(torch.abs(target_result.loop_gain_used * target_result.local_slope))
            total_margin += float(margin.item())
            steps_seen += 1

        self._bind_runtime_stats()
        denom = max(weight_norm, 1.0)
        self.last_train_metrics = {
            "local_loss": total_local_loss / denom,
            "proxy_loss": total_proxy_loss / denom,
            "replay_loss": total_replay_loss / denom,
            "alpha_mean": total_alpha / max(steps_seen, 1),
            "mu_mean": total_mu / max(steps_seen, 1),
            "mu_used_mean": total_mu_used / max(steps_seen, 1),
            "delta_abs_mean": total_delta / max(steps_seen, 1),
            "slope_abs_mean": total_slope / max(steps_seen, 1),
            "stability_margin": total_margin / max(steps_seen, 1),
        }
        next_state = self.wrapper.runtime_state.recurrent_state
        if next_state is None:
            next_state = self.get_zero_recurrent_state(batch_size)
        hidden_next, cell_next = next_state
        if not return_loss:
            return None, (hidden_next.detach(), cell_next.detach())
        return total_local_loss / denom, (hidden_next.detach(), cell_next.detach())

    def run_one_cycle_and_update_directly(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | tuple[Any, Any] | list[Any] | None,
    ) -> tuple[float, tuple[torch.Tensor, torch.Tensor]]:
        loss_out, state_out = self._run_cycle_core(inputs_cycle, targets_cycle, h_prev_cycle, return_loss=True)
        return float(0.0 if loss_out is None else loss_out), state_out

    def run_one_cycle_and_update_directly_noloss(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | tuple[Any, Any] | list[Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, state_out = self._run_cycle_core(inputs_cycle, targets_cycle, h_prev_cycle, return_loss=False)
        return state_out

    def forward_cycle(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | tuple[Any, Any] | list[Any] | None,
    ) -> tuple[list[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        inputs = torch.as_tensor(inputs_cycle, dtype=torch.float32, device=self.device)
        batch_size = int(inputs.shape[0])
        state = self._normalize_recurrent_state(h_prev_cycle, batch_size)
        if state is None:
            state = self.get_zero_recurrent_state(batch_size)
        outputs: list[torch.Tensor] = []
        with torch.no_grad():
            for step_idx in range(int(inputs.shape[2])):
                step_output = self.block(inputs[:, :, step_idx], state)
                state = step_output.next_state
                logits = self.readout(step_output.output)
                outputs.append(logits.T)
        hidden, cell = state
        return outputs, (hidden.detach(), cell.detach())


class _AutoDiffConvRecurrentBlock(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        encoder_output_channels: int,
        hidden_channels: int,
        *,
        kernel_size: int,
        train_encoder: bool,
        seed: int | None,
        device: torch.device,
        channels_last: bool,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.encoder = encoder.to(device)
        self.hidden_channels = int(hidden_channels)
        self.padding = int(kernel_size) // 2
        self.train_encoder = bool(train_encoder)
        self.use_channels_last = bool(channels_last and device.type == "cuda")
        self.W_xh = nn.Parameter(
            torch.as_tensor(
                rng.standard_normal((hidden_channels, encoder_output_channels, 1, 1)).astype(np.float32) * 0.1,
                dtype=torch.float32,
                device=device,
            )
        )
        self.W_hh = nn.Parameter(
            torch.as_tensor(
                rng.standard_normal((hidden_channels, hidden_channels, int(kernel_size), int(kernel_size))).astype(
                    np.float32
                ),
                dtype=torch.float32,
                device=device,
            )
        )
        self.b_h = nn.Parameter(torch.zeros((1, hidden_channels, 1, 1), dtype=torch.float32, device=device))
        if not self.train_encoder:
            for param in self.encoder.parameters():
                param.requires_grad_(False)

    def _format_4d(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.use_channels_last and tensor.ndim == 4:
            return tensor.contiguous(memory_format=torch.channels_last)
        return tensor.contiguous()

    def encode_input(self, image: torch.Tensor) -> torch.Tensor:
        image = self._format_4d(image)
        if self.train_encoder:
            return self._format_4d(self.encoder(image))
        with torch.no_grad():
            features = self.encoder(image)
        return self._format_4d(features.detach())

    def zero_state(
        self,
        batch_size: int,
        height: int,
        width: int,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        target_device = self.W_hh.device if device is None else torch.device(device)
        hidden = torch.zeros(
            (int(batch_size), self.hidden_channels, int(height), int(width)),
            dtype=torch.float32,
            device=target_device,
        )
        return self._format_4d(hidden)

    def recurrent_step(self, features: torch.Tensor, state: torch.Tensor | None = None) -> COLAStepOutput:
        if state is None:
            state = self.zero_state(int(features.shape[0]), int(features.shape[2]), int(features.shape[3]), device=features.device)
        state = self._format_4d(state)
        preactivation = F.conv2d(state, self.W_hh, padding=self.padding) + F.conv2d(features, self.W_xh) + self.b_h
        hidden = torch.tanh(preactivation)
        hidden = self._format_4d(hidden)
        return COLAStepOutput(
            output=hidden,
            next_state=hidden,
            tensors={
                "state": preactivation,
                "activation": hidden,
                "hidden": hidden,
                "features": features,
                "previous_hidden": state,
            },
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor | None = None) -> COLAStepOutput:
        features = self.encode_input(image)
        return self.recurrent_step(features, state)


class TorchAutoDiffCOLAConvRNN(nn.Module):
    """ConvRNN task model that reuses the generic autodiff COLA wrapper."""

    def __init__(
        self,
        *,
        in_channels: int,
        encoder: nn.Module,
        encoder_output_channels: int,
        hidden_channels: int,
        output_size: int,
        steps: int,
        eta: float = 1e-3,
        lambda_window: int = 50,
        alpha_rho: float = 0.995,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        train_encoder: bool = False,
        seed: int | None = None,
        device: torch.device | str | None = None,
        kernel_size: int = 3,
        runtime_opt: str = "none",
        channels_last: bool = False,
    ) -> None:
        super().__init__()
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        self.device = torch.device("cpu" if device is None else device)
        self.input_size = int(in_channels)
        self.hidden_size = int(hidden_channels)
        self.output_size = int(output_size)
        self.steps = max(1, int(steps))
        self.eta = float(eta)
        self.loss_mode = str(loss_mode)
        self.max_grad_norm = float(max_grad_norm)
        self.train_encoder = bool(train_encoder)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.use_channels_last = bool(channels_last and self.device.type == "cuda")
        self.cola_impl = "autodiff"
        self.online_updates_per_step = True
        self.step_weights: torch.Tensor | None = None
        self.runtime_opt = "none"
        self.requested_runtime_opt = str(runtime_opt).strip().lower()

        self._alpha_rho = float(alpha_rho)
        self._lambda_window = max(2, int(lambda_window))
        self._lambda_rho = (self._lambda_window - 1) / self._lambda_window
        self._lambda_cap = 0.99
        self._denom_floor = 1e-3

        self.block = _AutoDiffConvRecurrentBlock(
            encoder=encoder,
            encoder_output_channels=int(encoder_output_channels),
            hidden_channels=self.hidden_size,
            kernel_size=self.kernel_size,
            train_encoder=self.train_encoder,
            seed=seed,
            device=self.device,
            channels_last=self.use_channels_last,
        ).to(self.device)
        self.encoder = self.block.encoder
        self.readout = _ManualLinearHead(
            self.hidden_size,
            self.output_size,
            seed=seed,
            device=self.device,
            bias_column=False,
        ).to(self.device)
        self.wrapper = COLALayerWrapper(
            self.block,
            target_specs=[
                COLATargetSpec(
                    name="hidden",
                    state="state",
                    activation="activation",
                    alpha_rho=self.alpha_rho,
                    mu_rho=self.lambda_rho,
                    mu_cap=self.lambda_cap,
                    denom_floor=self.denom_floor,
                )
            ],
            local_head=self.readout,
            loss_fn=self._loss_fn,
            detach_recurrent_state=True,
        ).to(self.device)
        self.optimizer = COLAOptimizer(
            core_params=self._core_parameters(),
            replay_params=list(self.readout.parameters()),
            lr=self.eta,
            update_mode="sgd",
        )
        self._zero_hidden_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        self.last_train_metrics: dict[str, float] = {}
        self.reset_learning_state()

    @property
    def alpha_rho(self) -> float:
        return self._alpha_rho

    @property
    def W_hh(self) -> torch.Tensor:
        return self.block.W_hh

    @property
    def W_xh(self) -> torch.Tensor:
        return self.block.W_xh

    @property
    def b_h(self) -> torch.Tensor:
        return self.block.b_h

    @property
    def W_hy(self) -> torch.Tensor:
        return self.readout.W_hy

    @property
    def b_y(self) -> torch.Tensor:
        return self.readout.b_y

    @property
    def lambda_window(self) -> int:
        return self._lambda_window

    @property
    def lambda_rho(self) -> float:
        return self._lambda_rho

    @property
    def lambda_cap(self) -> float:
        return self._lambda_cap

    @property
    def denom_floor(self) -> float:
        return self._denom_floor

    def _trainable_parameters(self) -> list[nn.Parameter]:
        params = list(self.readout.parameters()) + [self.block.W_xh, self.block.W_hh, self.block.b_h]
        if self.train_encoder:
            params.extend(param for param in self.encoder.parameters() if param.requires_grad)
        return params

    def _core_parameters(self) -> list[nn.Parameter]:
        params = [self.block.W_xh, self.block.W_hh, self.block.b_h]
        if self.train_encoder:
            params.extend(param for param in self.encoder.parameters() if param.requires_grad)
        return params

    def _sync_rule_hparams(self) -> None:
        if not self.wrapper.target_specs:
            return
        spec = self.wrapper.target_specs[0]
        spec.alpha_rho = float(self.alpha_rho)
        spec.mu_rho = float(self.lambda_rho)
        spec.mu_cap = float(self.lambda_cap)
        spec.denom_floor = float(self.denom_floor)
        rule = self.wrapper._rules[spec.name] if spec.name in self.wrapper._rules else None
        if rule is not None:
            rule.alpha_rho = float(self.alpha_rho)
            rule.loop_rho = float(self.lambda_rho)
            rule.loop_cap = float(self.lambda_cap)
            rule.denom_floor = float(self.denom_floor)

    def _bind_runtime_stats(self) -> None:
        target_state = self.wrapper.runtime_state.targets.get("hidden")
        if target_state is None:
            zero = torch.zeros((1, self.hidden_size, 1, 1), dtype=torch.float32, device=self.device)
            self.alpha_num = zero
            self.alpha_den = zero
            self.alpha_hat = zero
            self.S_A2 = zero
            self.S_AB = zero
            self.lambda_vals = zero
            return
        cola_state = target_state.cola_state
        self.alpha_num = cola_state.alpha_num
        self.alpha_den = cola_state.alpha_den
        self.alpha_hat = cola_state.alpha_hat
        self.S_A2 = cola_state.loop_a2
        self.S_AB = cola_state.loop_ab
        self.lambda_vals = cola_state.loop_gain

    def _prime_runtime_state(self) -> None:
        runtime_state = self.wrapper.build_runtime_state()
        fake_state = torch.zeros((1, self.hidden_size, 1, 1), dtype=torch.float32, device=self.device)
        fake_output = COLAStepOutput(
            output=fake_state,
            next_state=fake_state,
            tensors={"state": fake_state, "activation": fake_state},
        )
        self.wrapper._ensure_target_state(self.wrapper.target_specs[0], fake_output, runtime_state)
        self.wrapper.runtime_state = runtime_state
        self._sync_rule_hparams()
        self._bind_runtime_stats()

    def reset_optimizer(self) -> None:
        self.optimizer = COLAOptimizer(
            core_params=self._core_parameters(),
            replay_params=list(self.readout.parameters()),
            lr=self.eta,
            update_mode="sgd",
        )

    def reset_state_buffers(self) -> None:
        self._zero_hidden_cache = {}
        self.wrapper.runtime_state.recurrent_state = None

    def reset_learning_state(self) -> None:
        self._prime_runtime_state()
        self._clear_sequence_state()
        self.last_train_metrics = {}

    def _clear_sequence_state(self) -> None:
        self.wrapper.runtime_state.recurrent_state = None
        self.wrapper.runtime_state.step = 0
        for target in self.wrapper.runtime_state.targets.values():
            target.prev_delta = None
            target.prev_feedback = None
            target.prev_slope = None

    def _begin_sequence(self, initial_state: torch.Tensor | None) -> None:
        self._clear_sequence_state()
        if initial_state is not None:
            self.wrapper.runtime_state.recurrent_state = initial_state.detach()

    def get_zero_hidden_state(self, batch_size: int, height: int, width: int) -> torch.Tensor:
        key = (int(batch_size), int(height), int(width))
        hidden = self._zero_hidden_cache.get(key)
        if hidden is None or hidden.device != self.device:
            hidden = self.block.zero_state(key[0], key[1], key[2], device=self.device)
            self._zero_hidden_cache[key] = hidden
        else:
            hidden.zero_()
        return hidden

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        fan_in = self.hidden_size * self.kernel_size * self.kernel_size
        std_dev = float(g) / math.sqrt(max(1, fan_in))
        w_hh = rng.standard_normal(tuple(self.block.W_hh.shape)).astype(np.float32) * std_dev
        with torch.no_grad():
            self.block.W_hh.copy_(torch.as_tensor(w_hh, dtype=torch.float32, device=self.device))

    def extract_params_np(self) -> dict[str, np.ndarray]:
        return {
            "W_hh": self.block.W_hh.detach().cpu().numpy().copy(),
            "W_xh": self.block.W_xh.detach().cpu().numpy().copy(),
            "b_h": self.block.b_h.detach().cpu().numpy().copy(),
            "W_hy": self.readout.W_hy.detach().cpu().numpy().copy(),
            "b_y": self.readout.b_y.detach().cpu().numpy().copy(),
            "enc_conv1_w": self.encoder.conv1.weight.detach().cpu().numpy().copy(),
            "enc_conv1_b": self.encoder.conv1.bias.detach().cpu().numpy().copy(),
            "enc_conv2_w": self.encoder.conv2.weight.detach().cpu().numpy().copy(),
            "enc_conv2_b": self.encoder.conv2.bias.detach().cpu().numpy().copy(),
        }

    def load_params_np(self, params: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            self.block.W_hh.copy_(torch.as_tensor(params["W_hh"], dtype=torch.float32, device=self.device))
            self.block.W_xh.copy_(torch.as_tensor(params["W_xh"], dtype=torch.float32, device=self.device))
            self.block.b_h.copy_(torch.as_tensor(params["b_h"], dtype=torch.float32, device=self.device))
            self.readout.W_hy.copy_(torch.as_tensor(params["W_hy"], dtype=torch.float32, device=self.device))
            self.readout.b_y.copy_(torch.as_tensor(params["b_y"], dtype=torch.float32, device=self.device))
            self.encoder.conv1.weight.copy_(torch.as_tensor(params["enc_conv1_w"], dtype=torch.float32, device=self.device))
            self.encoder.conv1.bias.copy_(torch.as_tensor(params["enc_conv1_b"], dtype=torch.float32, device=self.device))
            self.encoder.conv2.weight.copy_(torch.as_tensor(params["enc_conv2_w"], dtype=torch.float32, device=self.device))
            self.encoder.conv2.bias.copy_(torch.as_tensor(params["enc_conv2_b"], dtype=torch.float32, device=self.device))

    def calculate_lyapunov_exponent(
        self,
        driver_input: np.ndarray | torch.Tensor,
        *,
        steps: int | None = None,
        eps: float = 1e-8,
        num_vectors: int | None = None,
    ) -> float:
        """Estimate the ConvRNN hidden-state LE with JVP vectors and QR.

        Materializing the full convolutional Jacobian is impractical. The JVP
        path applies J_t q directly, then QR-normalizes the tangent vectors,
        which is mathematically the same Benettin estimator used in main.tex.
        """

        steps = int(steps or self.steps)
        steps = max(steps, 50)
        driver = torch.as_tensor(driver_input, dtype=torch.float32, device=self.device)
        if driver.ndim == 3:
            driver = driver.unsqueeze(0)
        driver = self.block._format_4d(driver)
        features = self.block.encode_input(driver).detach().to(dtype=torch.float64)
        hidden = torch.zeros(
            (1, self.hidden_size, int(features.shape[2]), int(features.shape[3])),
            dtype=torch.float64,
            device=self.device,
        )
        if num_vectors is None:
            num_vectors = 1
        num_vectors = max(1, min(int(num_vectors), hidden.numel()))
        vecs = torch.randn((num_vectors,) + tuple(hidden.shape), dtype=torch.float64, device=self.device)
        vecs_flat = vecs.reshape(num_vectors, -1).T
        q_mat, _ = torch.linalg.qr(vecs_flat, mode="reduced")
        vecs = q_mat.T.reshape((num_vectors,) + tuple(hidden.shape))
        log_diag_sum = torch.zeros((num_vectors,), dtype=torch.float64, device=self.device)
        w_hh = self.block.W_hh.detach().to(dtype=torch.float64)
        w_xh = self.block.W_xh.detach().to(dtype=torch.float64)
        b_h = self.block.b_h.detach().to(dtype=torch.float64)

        def step_fn(h_state: torch.Tensor) -> torch.Tensor:
            return torch.tanh(F.conv2d(h_state, w_hh, padding=self.padding) + F.conv2d(features, w_xh) + b_h)

        for _ in range(steps):
            hidden = hidden.detach()
            vecs = vecs.detach()
            jv_list: list[torch.Tensor] = []
            hidden_next: torch.Tensor | None = None
            with torch.enable_grad():
                hidden_req = hidden.detach().requires_grad_(True)
                for vec_idx in range(num_vectors):
                    hidden_out, jvp = torch.autograd.functional.jvp(step_fn, (hidden_req,), (vecs[vec_idx],))
                    if hidden_next is None:
                        hidden_next = hidden_out
                    jv_list.append(jvp)
            if hidden_next is None:
                return float("nan")
            jv_mat = torch.stack([jv.reshape(-1) for jv in jv_list], dim=1)
            q_mat, r_mat = torch.linalg.qr(jv_mat, mode="reduced")
            diag = torch.diagonal(r_mat)
            if not torch.all(torch.isfinite(diag)):
                return float("nan")
            log_diag_sum = log_diag_sum + torch.log(torch.abs(diag) + eps)
            vecs = q_mat.T.reshape((num_vectors,) + tuple(hidden.shape))
            hidden = hidden_next.detach()
        return float(torch.max(log_diag_sum / max(steps, 1)).item())

    def _loss_fn(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_mode == "ce":
            return _classification_loss(logits, target)
        return _mse_loss(logits, target)

    def _weighted_objective(self, step_weight: float):
        weight = float(step_weight)

        def objective(step_output: COLAStepOutput, target: torch.Tensor) -> torch.Tensor:
            pooled = step_output.output.mean(dim=(2, 3))
            logits = self.readout(pooled)
            loss = self._loss_fn(logits, target)
            if weight != 1.0:
                loss = loss * weight
            return loss

        return objective

    def _normalize_hidden_state(self, state: np.ndarray | torch.Tensor | None) -> torch.Tensor | None:
        if state is None:
            return None
        hidden = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        return self.block._format_4d(hidden)

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> tuple[float, torch.Tensor]:
        inputs = torch.as_tensor(inputs_batch, dtype=torch.float32, device=self.device)
        inputs = self.block._format_4d(inputs)
        targets = torch.as_tensor(targets_batch, dtype=torch.float32, device=self.device)
        initial_state = self._normalize_hidden_state(h_prev_batch)
        self._begin_sequence(initial_state)
        self._sync_rule_hparams()

        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = torch.as_tensor(step_weights, dtype=torch.float32, device=self.device)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(targets.shape[2])
        weight_norm = max(weight_norm, 1.0)

        total_local_loss = 0.0
        total_proxy_loss = 0.0
        total_replay_loss = 0.0
        total_alpha = 0.0
        total_mu = 0.0
        total_mu_used = 0.0
        total_delta = 0.0
        total_slope = 0.0
        total_margin = 0.0
        steps_seen = 0

        for step_idx in range(int(targets.shape[2])):
            step_weight = float(step_weights[step_idx].item()) if step_weights is not None else 1.0
            objective = self._weighted_objective(step_weight)
            result = self.optimizer.online_step(
                self.wrapper,
                inputs,
                runtime_state=self.wrapper.runtime_state,
                target=targets[:, :, step_idx],
                local_objective=objective,
                replay_objective=objective,
                core_params=self._core_parameters(),
                replay_params=list(self.readout.parameters()),
                assign_grads=True,
                zero_grad=True,
                clip_grad_norm=self.max_grad_norm,
            )
            target_result = result.target_results["hidden"]
            total_local_loss += float(result.local_loss.item())
            total_proxy_loss += float(result.proxy_loss.item())
            if result.replay_loss is not None:
                total_replay_loss += float(result.replay_loss.item())
            total_alpha += float(target_result.alpha.mean().item())
            total_mu += float(target_result.loop_gain.mean().item())
            total_mu_used += float(target_result.loop_gain_used.mean().item())
            total_delta += float(target_result.delta.abs().mean().item())
            total_slope += float(target_result.local_slope.abs().mean().item())
            margin = 1.0 - torch.max(torch.abs(target_result.loop_gain_used * target_result.local_slope))
            total_margin += float(margin.item())
            steps_seen += 1

        self._bind_runtime_stats()
        denom = max(weight_norm, 1.0)
        self.last_train_metrics = {
            "local_loss": total_local_loss / denom,
            "proxy_loss": total_proxy_loss / denom,
            "replay_loss": total_replay_loss / denom,
            "alpha_mean": total_alpha / max(steps_seen, 1),
            "mu_mean": total_mu / max(steps_seen, 1),
            "mu_used_mean": total_mu_used / max(steps_seen, 1),
            "delta_abs_mean": total_delta / max(steps_seen, 1),
            "slope_abs_mean": total_slope / max(steps_seen, 1),
            "stability_margin": total_margin / max(steps_seen, 1),
        }
        next_state = self.wrapper.runtime_state.recurrent_state
        if next_state is None:
            with torch.no_grad():
                features = self.block.encode_input(inputs)
            next_state = self.get_zero_hidden_state(int(inputs.shape[0]), int(features.shape[2]), int(features.shape[3]))
        return total_local_loss / denom, next_state.detach()

    def train_batch_noloss(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> torch.Tensor:
        _, next_state = self.train_batch(inputs_batch, targets_batch, h_prev_batch)
        return next_state

    def forward_cycle(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor | None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        inputs = torch.as_tensor(inputs_cycle, dtype=torch.float32, device=self.device)
        inputs = self.block._format_4d(inputs)
        h_state = self._normalize_hidden_state(h_prev_cycle)
        outputs: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(self.steps):
                step_output = self.block(inputs, h_state)
                h_state = step_output.next_state
                pooled = step_output.output.mean(dim=(2, 3))
                outputs.append(self.readout(pooled))
        if h_state is None:
            with torch.no_grad():
                features = self.block.encode_input(inputs)
            h_state = self.get_zero_hidden_state(int(inputs.shape[0]), int(features.shape[2]), int(features.shape[3]))
        return outputs, h_state.detach()
