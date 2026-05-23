"""UORO baseline for the shared tanh-RNN comparison tasks."""

# [Module Guide]
# - Imports And Dependencies: line 16
# - Runtime Setup And Shared Configuration: line 27
# - Functions And Task Logic: line 33
# - Classes And Data Containers: line 63
# - Function `_to_tensor`: line 35
# - Function `_softmax`: line 45
# - Function `_clip_grads`: line 51
# - Class `TorchUORORNN`: line 65
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch


# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def _to_tensor(
    array: np.ndarray | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if torch.is_tensor(array):
        return array.to(device=device, dtype=dtype)
    return torch.as_tensor(array, dtype=dtype, device=device)


def _softmax(logits: torch.Tensor) -> torch.Tensor:
    logits_shifted = logits - torch.max(logits, dim=0, keepdim=True).values
    exp_logits = torch.exp(logits_shifted)
    return exp_logits / (torch.sum(exp_logits, dim=0, keepdim=True) + 1e-12)


def _clip_grads(grads: List[torch.Tensor], max_norm: float) -> List[torch.Tensor]:
    if max_norm <= 0:
        return grads
    total_norm_sq = torch.zeros((), device=grads[0].device)
    for grad in grads:
        total_norm_sq = total_norm_sq + torch.sum(grad**2)
    total_norm = torch.sqrt(total_norm_sq)
    scale = torch.clamp(float(max_norm) / (total_norm + 1e-8), max=1.0)
    return [grad * scale for grad in grads]


# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class TorchUORORNN:
    """Vanilla tanh-RNN trained with the vector UORO recurrence."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        eta: float = 1e-3,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        epsilon_perturbation: float = 1e-7,
        epsilon_stability: float = 1e-7,
        seed: int = 1234,
        device: torch.device | str | None = None,
        runtime_opt: str = "none",
    ) -> None:
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.loss_mode = str(loss_mode)
        self.max_grad_norm = float(max_grad_norm)
        self.epsilon_perturbation = float(epsilon_perturbation)
        self.epsilon_stability = float(epsilon_stability)
        self.device = torch.device(device) if device is not None else DEFAULT_DEVICE
        self.step_weights: torch.Tensor | None = None
        self.runtime_opt = str(runtime_opt).strip().lower()
        if self.runtime_opt == "cuda_graph":
            if self.device.type != "cuda" or not torch.cuda.is_available() or not hasattr(torch.cuda, "CUDAGraph"):
                self.runtime_opt = "none"
        elif self.runtime_opt not in {"none", "tf32", "compile"}:
            self.runtime_opt = "none"
        self._seed = int(seed)
        param_rng = np.random.default_rng(self._seed)
        self._rng = np.random.default_rng(self._seed)

        input_scale = min(0.1, 1.0 / np.sqrt(max(1, self.input_size)))
        self.W_xh = _to_tensor(
            param_rng.standard_normal((self.hidden_size, self.input_size)).astype(np.float32) * input_scale,
            self.device,
        )
        self.W_hh = _to_tensor(
            param_rng.standard_normal((self.hidden_size, self.hidden_size)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_h = torch.zeros((self.hidden_size, 1), dtype=torch.float32, device=self.device)
        self.W_hy = _to_tensor(
            param_rng.standard_normal((self.output_size, self.hidden_size)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((self.output_size, 1), dtype=torch.float32, device=self.device)
        self._zero_hidden_cache: Dict[int, torch.Tensor] = {}
        self._cuda_graph_cache: Dict[str, Any] | None = None

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(int(seed) if seed is not None else int(g * 1000))
        input_scale = min(0.1, 1.0 / np.sqrt(max(1, self.input_size)))
        self.W_xh = _to_tensor(
            rng.standard_normal(self.W_xh.shape).astype(np.float32) * input_scale,
            self.device,
        )
        self.W_hh = _to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * (float(g) / np.sqrt(max(1, self.hidden_size))),
            self.device,
        )
        self.b_h = torch.zeros(self.b_h.shape, dtype=torch.float32, device=self.device)
        self.W_hy = _to_tensor(
            rng.standard_normal(self.W_hy.shape).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros(self.b_y.shape, dtype=torch.float32, device=self.device)

    def reset_state_buffers(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._zero_hidden_cache = {}
        self._cuda_graph_cache = None

    def reset_optimizer(self) -> None:
        return

    def zero_state(self, batch_size: int) -> torch.Tensor:
        batch = max(1, int(batch_size))
        hidden = self._zero_hidden_cache.get(batch)
        if hidden is None or hidden.device != self.device:
            hidden = torch.zeros((self.hidden_size, batch), dtype=torch.float32, device=self.device)
            self._zero_hidden_cache[batch] = hidden
        else:
            hidden.zero_()
        return hidden

    def _sample_rademacher(self, shape: Tuple[int, ...]) -> torch.Tensor:
        noise = self._rng.integers(low=0, high=2, size=shape, dtype=np.int8).astype(np.float32)
        noise = noise * 2.0 - 1.0
        return torch.as_tensor(noise, dtype=torch.float32, device=self.device)

    def _snapshot_exact_state(self) -> Dict[str, torch.Tensor]:
        return {
            "W_xh": self.W_xh.detach().clone(),
            "W_hh": self.W_hh.detach().clone(),
            "b_h": self.b_h.detach().clone(),
            "W_hy": self.W_hy.detach().clone(),
            "b_y": self.b_y.detach().clone(),
        }

    def _restore_exact_state(self, snapshot: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.W_xh.copy_(snapshot["W_xh"])
            self.W_hh.copy_(snapshot["W_hh"])
            self.b_h.copy_(snapshot["b_h"])
            self.W_hy.copy_(snapshot["W_hy"])
            self.b_y.copy_(snapshot["b_y"])

    def _train_batch_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev: torch.Tensor,
        noise_seq: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, time_steps = inputs.shape
        eps = 1e-12
        eps_fd = max(self.epsilon_perturbation, 1e-12)

        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = _to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        theta_tilde_hh = torch.zeros_like(self.W_hh)
        theta_tilde_xh = torch.zeros_like(self.W_xh)
        theta_tilde_bh = torch.zeros_like(self.b_h)
        s_tilde = torch.zeros_like(h_prev)

        total_loss = torch.zeros((), device=self.device)
        with torch.no_grad():
            for t in range(time_steps):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                x_t = inputs[:, :, t].T
                y_true_t = targets[:, :, t].T

                a_t = self.W_hh @ h_prev + self.W_xh @ x_t + self.b_h
                h_t = torch.tanh(a_t)
                y_hat_t = self.W_hy @ h_t + self.b_y

                if self.loss_mode == "ce":
                    probs = _softmax(y_hat_t)
                    dL_dyhat = (probs - y_true_t) * step_weight
                    loss_t = step_weight * -torch.mean(torch.sum(y_true_t * torch.log(probs + eps), dim=0))
                else:
                    error = y_hat_t - y_true_t
                    dL_dyhat = error * step_weight
                    loss_t = step_weight * 0.5 * torch.mean(torch.sum(error**2, dim=0))

                total_loss = total_loss + loss_t

                dL_dh_t = self.W_hy.T @ dL_dyhat
                psi_t = 1.0 - h_t**2
                q_t = psi_t * dL_dh_t

                dW_hh_direct = (q_t @ h_prev.T) / batch_size
                dW_xh_direct = (q_t @ x_t.T) / batch_size
                db_h_direct = torch.sum(q_t, dim=1, keepdim=True) / batch_size
                dW_hy = (dL_dyhat @ h_t.T) / batch_size
                db_y = torch.sum(dL_dyhat, dim=1, keepdim=True) / batch_size

                dL_dstate_old = self.W_hh.T @ q_t
                indirect_scale = torch.sum(dL_dstate_old * s_tilde) / batch_size
                dW_hh = dW_hh_direct + indirect_scale * theta_tilde_hh
                dW_xh = dW_xh_direct + indirect_scale * theta_tilde_xh
                db_h = db_h_direct + indirect_scale * theta_tilde_bh

                if noise_seq is None:
                    nu_t = self._sample_rademacher((self.hidden_size, batch_size))
                else:
                    nu_t = noise_seq[t]
                state_old_perturbed = h_prev + s_tilde * eps_fd
                a_t_perturbed = self.W_hh @ state_old_perturbed + self.W_xh @ x_t + self.b_h
                h_t_perturbed = torch.tanh(a_t_perturbed)
                state_deriv = (h_t_perturbed - h_t) / eps_fd
                tangent_signal = psi_t * nu_t
                theta_contrib_hh = tangent_signal @ h_prev.T
                theta_contrib_xh = tangent_signal @ x_t.T
                theta_contrib_bh = torch.sum(tangent_signal, dim=1, keepdim=True)

                theta_norm = torch.sqrt(
                    torch.sum(theta_tilde_hh**2) + torch.sum(theta_tilde_xh**2) + torch.sum(theta_tilde_bh**2)
                )
                state_norm = torch.sqrt(torch.sum(state_deriv**2))
                contrib_norm = torch.sqrt(
                    torch.sum(theta_contrib_hh**2)
                    + torch.sum(theta_contrib_xh**2)
                    + torch.sum(theta_contrib_bh**2)
                )
                nu_norm = torch.sqrt(torch.sum(nu_t**2))

                rho_0 = torch.sqrt((theta_norm + self.epsilon_stability) / (state_norm + self.epsilon_stability))
                rho_1 = torch.sqrt((contrib_norm + self.epsilon_stability) / (nu_norm + self.epsilon_stability))
                rho_0 = torch.clamp(rho_0, min=self.epsilon_stability)
                rho_1 = torch.clamp(rho_1, min=self.epsilon_stability)

                dW_hh, dW_xh, db_h, dW_hy, db_y = _clip_grads(
                    [dW_hh, dW_xh, db_h, dW_hy, db_y],
                    self.max_grad_norm,
                )

                self.W_hh.add_(-self.eta * dW_hh)
                self.W_xh.add_(-self.eta * dW_xh)
                self.b_h.add_(-self.eta * db_h)
                self.W_hy.add_(-self.eta * dW_hy)
                self.b_y.add_(-self.eta * db_y)

                s_tilde = rho_0 * state_deriv + rho_1 * nu_t
                theta_tilde_hh = theta_tilde_hh / rho_0 + theta_contrib_hh / rho_1
                theta_tilde_xh = theta_tilde_xh / rho_0 + theta_contrib_xh / rho_1
                theta_tilde_bh = theta_tilde_bh / rho_0 + theta_contrib_bh / rho_1
                h_prev = h_t

        return total_loss / weight_norm, h_prev

    def _prepare_cuda_graph(self, inputs: torch.Tensor, targets: torch.Tensor) -> bool:
        if self.runtime_opt != "cuda_graph" or self.device.type != "cuda":
            return False
        batch_size = int(inputs.shape[0])
        time_steps = int(inputs.shape[2])
        shape_key = (
            tuple(int(dim) for dim in inputs.shape),
            tuple(int(dim) for dim in targets.shape),
            (time_steps, self.hidden_size, batch_size),
        )
        cache = self._cuda_graph_cache
        if cache is not None and cache.get("shape_key") == shape_key:
            return True
        try:
            static_inputs = torch.empty_like(inputs)
            static_targets = torch.empty_like(targets)
            static_h0 = self.zero_state(batch_size).clone()
            static_noise = torch.empty((time_steps, self.hidden_size, batch_size), dtype=torch.float32, device=self.device)
            static_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            static_h_last = torch.zeros_like(static_h0)
            static_inputs.copy_(inputs)
            static_targets.copy_(targets)
            static_noise.fill_(1.0)
            snapshot = self._snapshot_exact_state()

            def _captured_step() -> None:
                loss_t, h_last_t = self._train_batch_core(static_inputs, static_targets, static_h0, noise_seq=static_noise)
                static_loss.copy_(loss_t)
                static_h_last.copy_(h_last_t)

            warmup_stream = torch.cuda.Stream(device=self.device)
            warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(warmup_stream):
                for _ in range(2):
                    _captured_step()
            torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)
            self._restore_exact_state(snapshot)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _captured_step()
            self._restore_exact_state(snapshot)
            self._cuda_graph_cache = {
                "shape_key": shape_key,
                "inputs": static_inputs,
                "targets": static_targets,
                "h0": static_h0,
                "noise": static_noise,
                "loss": static_loss,
                "h_last": static_h_last,
                "graph": graph,
            }
            return True
        except Exception:
            self._cuda_graph_cache = None
            self.runtime_opt = "none"
            return False

    def train_batch_cuda_graph(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        inputs = _to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = _to_tensor(targets_batch, self.device, dtype=torch.float32)
        if not self._prepare_cuda_graph(inputs, targets):
            h_prev = self.zero_state(int(inputs.shape[0]))
            return self.train_batch(inputs, targets, h_prev)
        cache = self._cuda_graph_cache
        if cache is None:
            h_prev = self.zero_state(int(inputs.shape[0]))
            return self.train_batch(inputs, targets, h_prev)
        batch_size = int(inputs.shape[0])
        time_steps = int(inputs.shape[2])
        cache["inputs"].copy_(inputs)
        cache["targets"].copy_(targets)
        cache["h0"].zero_()
        cache["noise"].copy_(self._sample_rademacher((time_steps, self.hidden_size, batch_size)))
        cache["graph"].replay()
        return float(cache["loss"].item()), cache["h_last"].detach()

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        inputs = _to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = _to_tensor(targets_batch, self.device, dtype=torch.float32)
        h_prev = _to_tensor(h_prev_batch, self.device, dtype=torch.float32)
        loss_out, h_prev = self._train_batch_core(inputs, targets, h_prev)
        return float(loss_out.item()), h_prev

    def forward_cycle(
        self,
        inputs: np.ndarray | torch.Tensor,
        h_prev: np.ndarray | torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        return_numpy = not torch.is_tensor(inputs)
        inputs_t = _to_tensor(inputs, self.device, dtype=torch.float32)
        h_prev_t = _to_tensor(h_prev, self.device, dtype=torch.float32)
        outputs: List[torch.Tensor] = []
        with torch.no_grad():
            for t in range(inputs_t.shape[2]):
                x_t = inputs_t[:, :, t].T
                a_t = self.W_hh @ h_prev_t + self.W_xh @ x_t + self.b_h
                h_prev_t = torch.tanh(a_t)
                outputs.append(self.W_hy @ h_prev_t + self.b_y)
        if return_numpy:
            outputs_np = [out.detach().cpu().numpy() for out in outputs]
            return outputs_np, h_prev_t.detach().cpu().numpy()
        return outputs, h_prev_t


UORORNN = TorchUORORNN
