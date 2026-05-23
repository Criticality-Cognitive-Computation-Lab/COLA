"""Rate-based E-Prop implementation used by the RNN comparison tasks."""

# [Module Guide]
# - Imports And Dependencies: line 16
# - Runtime Setup And Shared Configuration: line 27
# - Functions And Task Logic: line 33
# - Classes And Data Containers: line 63
# - Function `_to_tensor`: line 35
# - Function `_softmax`: line 45
# - Function `_clip_grads`: line 51
# - Class `TorchEPropRNN`: line 65
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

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
    for g in grads:
        total_norm_sq = total_norm_sq + torch.sum(g ** 2)
    total_norm = torch.sqrt(total_norm_sq)
    scale = torch.clamp(float(max_norm) / (total_norm + 1e-8), max=1.0)
    return [g * scale for g in grads]


# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class TorchEPropRNN:
    """
    Rate-based E-Prop (specifically the RFLO approximation).

    Features:
    - Uses eligibility traces with scalar decay.
    - Supports Online Learning (weights updated every timestep).
    - Includes Gradient Clipping (Default 5.0).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        eta: float = 1e-3,
        decay_lambda: float = 0.95,
        feedback: str = "symmetric",
        seed: int = 1234,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        device: torch.device | str | None = None,
        runtime_opt: str = "none",
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.eta = float(eta)
        self.decay_lambda = float(decay_lambda)
        self.loss_mode = loss_mode
        self.max_grad_norm = float(max_grad_norm)
        self.step_weights: torch.Tensor | None = None
        self.device = torch.device(device) if device is not None else DEFAULT_DEVICE
        self.runtime_opt = str(runtime_opt).strip().lower()
        if self.runtime_opt == "cuda_graph":
            if self.device.type != "cuda" or not torch.cuda.is_available() or not hasattr(torch.cuda, "CUDAGraph"):
                self.runtime_opt = "none"
        elif self.runtime_opt not in {"none", "tf32", "compile"}:
            self.runtime_opt = "none"

        feedback = feedback.lower()
        if feedback not in {"random", "symmetric"}:
            raise ValueError("feedback must be 'random' or 'symmetric'.")
        self.feedback_type = feedback

        rng = np.random.default_rng(seed)
        input_scale = min(0.1, 1.0 / np.sqrt(max(1, input_size)))
        self.W_xh = _to_tensor(
            rng.standard_normal((hidden_size, input_size)).astype(np.float32) * input_scale,
            self.device,
        )
        self.W_hh = _to_tensor(
            rng.standard_normal((hidden_size, hidden_size)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_h = torch.zeros((hidden_size, 1), dtype=torch.float32, device=self.device)
        self.W_hy = _to_tensor(
            rng.standard_normal((output_size, hidden_size)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((output_size, 1), dtype=torch.float32, device=self.device)

        self.B_fb: Optional[torch.Tensor] = None
        if self.feedback_type == "random":
            self.B_fb = _to_tensor(
                rng.standard_normal((hidden_size, output_size)).astype(np.float32)
                / np.sqrt(max(1, output_size)),
                self.device,
            )
        self._zero_hidden_cache: Dict[int, torch.Tensor] = {}
        self._cuda_graph_cache: Dict[str, Any] | None = None

    def reset_state_buffers(self) -> None:
        self._zero_hidden_cache = {}
        self._cuda_graph_cache = None

    def get_zero_hidden_state(self, batch_size: int) -> torch.Tensor:
        batch_size = int(batch_size)
        hidden = self._zero_hidden_cache.get(batch_size)
        if hidden is None or hidden.device != self.device:
            hidden = torch.zeros((self.hidden_size, batch_size), dtype=torch.float32, device=self.device)
            self._zero_hidden_cache[batch_size] = hidden
        else:
            hidden.zero_()
        return hidden

    def _snapshot_exact_state(self) -> Dict[str, torch.Tensor]:
        snapshot = {
            "W_xh": self.W_xh.detach().clone(),
            "W_hh": self.W_hh.detach().clone(),
            "b_h": self.b_h.detach().clone(),
            "W_hy": self.W_hy.detach().clone(),
            "b_y": self.b_y.detach().clone(),
        }
        if self.B_fb is not None:
            snapshot["B_fb"] = self.B_fb.detach().clone()
        return snapshot

    def _restore_exact_state(self, snapshot: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.W_xh.copy_(snapshot["W_xh"])
            self.W_hh.copy_(snapshot["W_hh"])
            self.b_h.copy_(snapshot["b_h"])
            self.W_hy.copy_(snapshot["W_hy"])
            self.b_y.copy_(snapshot["b_y"])
            if self.B_fb is not None and "B_fb" in snapshot:
                self.B_fb.copy_(snapshot["B_fb"])

    def initialize_weights_with_gain(self, g: float) -> None:
        # Re-seed the recurrent family per gain so gain scans compare the same
        # initialization pattern under different recurrent scales.
        rng = np.random.default_rng(int(g * 1000))
        input_scale = min(0.1, 1.0 / np.sqrt(max(1, self.input_size)))
        self.W_xh = _to_tensor(
            rng.standard_normal(self.W_xh.shape).astype(np.float32) * input_scale,
            self.device,
        )
        self.W_hh = _to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * (g / np.sqrt(self.hidden_size)),
            self.device,
        )
        self.b_h = torch.zeros(self.b_h.shape, dtype=torch.float32, device=self.device)
        self.W_hy = _to_tensor(
            rng.standard_normal(self.W_hy.shape).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros(self.b_y.shape, dtype=torch.float32, device=self.device)

    def _learning_signal(self, dL_dyhat: torch.Tensor) -> torch.Tensor:
        if self.feedback_type == "symmetric":
            return self.W_hy.T @ dL_dyhat
        if self.B_fb is None:
            raise RuntimeError("Random feedback matrix B_fb is None.")
        return self.B_fb @ dL_dyhat

    def _train_batch_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, time_steps = inputs.shape
        eps = 1e-12

        total_loss = torch.zeros((), device=self.device)
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = _to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        with torch.no_grad():
            if self.decay_lambda <= 0.0:
                for t in range(time_steps):
                    step_weight = step_weights[t] if step_weights is not None else 1.0
                    I_t = inputs[:, :, t].T
                    y_target_t = targets[:, :, t].T

                    x_t = self.W_hh @ h_prev + self.W_xh @ I_t + self.b_h
                    h_t = torch.tanh(x_t)
                    y_hat_t = self.W_hy @ h_t + self.b_y

                    if self.loss_mode == "ce":
                        probs = _softmax(y_hat_t)
                        dL_dyhat = (probs - y_target_t) * step_weight
                        loss_t = step_weight * -torch.mean(torch.sum(y_target_t * torch.log(probs + eps), dim=0))
                    else:
                        error_out = y_hat_t - y_target_t
                        dL_dyhat = error_out * step_weight
                        loss_t = step_weight * 0.5 * torch.mean(torch.sum(error_out**2, dim=0))

                    total_loss = total_loss + loss_t
                    l_t = self._learning_signal(dL_dyhat)
                    psi = (1.0 - h_t**2).T
                    h_prev_T = h_prev.T
                    I_t_T = I_t.T
                    l_batch = l_t.T
                    q = l_batch * psi

                    dW_hh_t = (q.T @ h_prev_T) / batch_size
                    dW_xh_t = (q.T @ I_t_T) / batch_size
                    db_h_t = torch.sum(q, dim=0, keepdim=True).T / batch_size
                    dW_hy_t = (dL_dyhat @ h_t.T) / batch_size
                    db_y_t = torch.sum(dL_dyhat, dim=1, keepdim=True) / batch_size

                    dW_xh_t, dW_hh_t, db_h_t, dW_hy_t, db_y_t = _clip_grads(
                        [dW_xh_t, dW_hh_t, db_h_t, dW_hy_t, db_y_t],
                        self.max_grad_norm,
                    )

                    self.W_xh.add_(-self.eta * dW_xh_t)
                    self.W_hh.add_(-self.eta * dW_hh_t)
                    self.b_h.add_(-self.eta * db_h_t)
                    self.W_hy.add_(-self.eta * dW_hy_t)
                    self.b_y.add_(-self.eta * db_y_t)
                    h_prev = h_t

                return total_loss / weight_norm, h_prev

            e_W_xh = torch.zeros(
                (batch_size, self.hidden_size, self.input_size),
                dtype=torch.float32,
                device=self.device,
            )
            e_W_hh = torch.zeros(
                (batch_size, self.hidden_size, self.hidden_size),
                dtype=torch.float32,
                device=self.device,
            )
            e_b_h = torch.zeros((batch_size, self.hidden_size), dtype=torch.float32, device=self.device)

            for t in range(time_steps):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                I_t = inputs[:, :, t].T
                y_target_t = targets[:, :, t].T

                x_t = self.W_hh @ h_prev + self.W_xh @ I_t + self.b_h
                h_t = torch.tanh(x_t)
                y_hat_t = self.W_hy @ h_t + self.b_y

                if self.loss_mode == "ce":
                    probs = _softmax(y_hat_t)
                    dL_dyhat = (probs - y_target_t) * step_weight
                    loss_t = step_weight * -torch.mean(torch.sum(y_target_t * torch.log(probs + eps), dim=0))
                else:
                    error_out = y_hat_t - y_target_t
                    dL_dyhat = error_out * step_weight
                    loss_t = step_weight * 0.5 * torch.mean(torch.sum(error_out**2, dim=0))

                total_loss = total_loss + loss_t
                l_t = self._learning_signal(dL_dyhat)
                psi = (1.0 - h_t**2).T
                h_prev_T = h_prev.T
                I_t_T = I_t.T

                e_W_hh = self.decay_lambda * e_W_hh + psi[:, :, None] * h_prev_T[:, None, :]
                e_W_xh = self.decay_lambda * e_W_xh + psi[:, :, None] * I_t_T[:, None, :]
                e_b_h = self.decay_lambda * e_b_h + psi
                l_batch = l_t.T

                dW_hh_t = torch.einsum("bi,bij->ij", l_batch, e_W_hh) / batch_size
                dW_xh_t = torch.einsum("bi,bij->ij", l_batch, e_W_xh) / batch_size
                db_h_t = torch.sum(l_batch * e_b_h, dim=0, keepdim=True).T / batch_size
                dW_hy_t = (dL_dyhat @ h_t.T) / batch_size
                db_y_t = torch.sum(dL_dyhat, dim=1, keepdim=True) / batch_size

                dW_xh_t, dW_hh_t, db_h_t, dW_hy_t, db_y_t = _clip_grads(
                    [dW_xh_t, dW_hh_t, db_h_t, dW_hy_t, db_y_t],
                    self.max_grad_norm,
                )

                self.W_xh.add_(-self.eta * dW_xh_t)
                self.W_hh.add_(-self.eta * dW_hh_t)
                self.b_h.add_(-self.eta * db_h_t)
                self.W_hy.add_(-self.eta * dW_hy_t)
                self.b_y.add_(-self.eta * db_y_t)
                h_prev = h_t

        return total_loss / weight_norm, h_prev

    def _prepare_cuda_graph(self, inputs: torch.Tensor, targets: torch.Tensor) -> bool:
        if self.runtime_opt != "cuda_graph" or self.device.type != "cuda":
            return False
        shape_key = (tuple(int(dim) for dim in inputs.shape), tuple(int(dim) for dim in targets.shape))
        cache = self._cuda_graph_cache
        if cache is not None and cache.get("shape_key") == shape_key:
            return True
        try:
            static_inputs = torch.empty_like(inputs)
            static_targets = torch.empty_like(targets)
            static_h0 = self.get_zero_hidden_state(int(inputs.shape[0])).clone()
            static_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            static_h_last = torch.zeros_like(static_h0)
            static_inputs.copy_(inputs)
            static_targets.copy_(targets)
            snapshot = self._snapshot_exact_state()

            def _captured_step() -> None:
                loss_t, h_last_t = self._train_batch_core(static_inputs, static_targets, static_h0)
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
            h_prev = self.get_zero_hidden_state(int(inputs.shape[0]))
            return self.train_batch(inputs, targets, h_prev)
        cache = self._cuda_graph_cache
        if cache is None:
            h_prev = self.get_zero_hidden_state(int(inputs.shape[0]))
            return self.train_batch(inputs, targets, h_prev)
        cache["inputs"].copy_(inputs)
        cache["targets"].copy_(targets)
        cache["h0"].zero_()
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
        self, inputs: np.ndarray | torch.Tensor, h_prev: np.ndarray | torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        return_numpy = not torch.is_tensor(inputs)
        inputs_t = _to_tensor(inputs, self.device, dtype=torch.float32)
        h_prev_t = _to_tensor(h_prev, self.device, dtype=torch.float32)
        outputs: List[torch.Tensor] = []
        with torch.no_grad():
            for t in range(inputs_t.shape[2]):
                I_t = inputs_t[:, :, t].T
                x_t = self.W_hh @ h_prev_t + self.W_xh @ I_t + self.b_h
                h_prev_t = torch.tanh(x_t)
                outputs.append(self.W_hy @ h_prev_t + self.b_y)
        if return_numpy:
            outputs_np = [out.detach().cpu().numpy() for out in outputs]
            return outputs_np, h_prev_t.detach().cpu().numpy()
        return outputs, h_prev_t

    def zero_state(self, batch_size: int) -> torch.Tensor:
        batch = max(1, int(batch_size))
        return self.get_zero_hidden_state(batch)


StandardEPropRNN = TorchEPropRNN
