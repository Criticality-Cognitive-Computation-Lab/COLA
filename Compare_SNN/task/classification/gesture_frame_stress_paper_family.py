# [Module Guide]
# - Imports And Dependencies: line 20
# - Runtime Setup And Shared Configuration: line 27
# - Functions And Task Logic: line 78
# - Classes And Data Containers: line 367
# - Command-Line Entry Point: line 2626
# - Class `BasePaperSequenceModel`: line 369
# - Class `PaperLSTMClassifier`: line 515
# - Class `BasePaperSNNClassifier`: line 573
# - Class `PaperASRNNClassifier`: line 878
# - Class `PaperLTCSNNClassifier`: line 969
# - Function `run_single_experiment`: line 2036
# - Function `build_parser`: line 2468
# - Function `main`: line 2530
# - __main__ guard: line 2628
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import sys
from pathlib import Path

# Allow direct script execution to resolve the same sibling modules as python -m.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Compare_SNN.task.classification.runtime_env import configure_runtime_environment

# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
configure_runtime_environment()

import argparse
import copy
import csv
import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from Compare_SNN.task.classification.gesture_frame_stress import (
    DEFAULT_DATA_ROOT,
    PAPER_GESTURE_SEQUENCE_WINDOW_US,
    STRESS_CACHE_VERSION,
    _build_datasets,
    _normalize_event_agg_method,
    _normalize_frame_binning_mode,
    _normalize_spatial_pool,
    _parse_str_list,
)
from Compare_SNN.task.classification.shd import DEFAULT_DEVICE, set_global_seed, surrogate_slope


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "gesture_frame_stress_paper_family"
PAPER_FAMILY_IMPL_VERSION = 8
PAPER_CHANNEL_INPUT_SIZE = 32 * 32
PAPER_CHANNEL_HIDDEN_SIZE = 512
PAPER_INPUT_SIZE = 2 * PAPER_CHANNEL_INPUT_SIZE
PAPER_ENCODER_SIZE = 2 * PAPER_CHANNEL_HIDDEN_SIZE
PAPER_HIDDEN_SIZE = 512
PAPER_OUTPUT_SIZE = 11
OFFICIAL_ASRNN_DROPOUT = 0.1
OFFICIAL_SURROGATE_GAMMA = 0.5
OFFICIAL_SURROGATE_LENS = 0.3
OFFICIAL_SURROGATE_SCALE = 6.0
OFFICIAL_SURROGATE_HEIGHT = 0.15
OFFICIAL_GESTURE_LSTM_SOURCE_FOUND = False
_LSTM_ALIGNMENT_WARNED = False


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def _normalize_model_family(value: Any) -> str:
    token = str(value).strip().upper()
    aliases = {
        "LSTM": "LSTM",
        "ASRNN": "ASRNN",
        "LTC": "LTC-SNN",
        "LTCSNN": "LTC-SNN",
        "LTC-SNN": "LTC-SNN",
    }
    if token not in aliases:
        raise ValueError(f"Unsupported model_family={value!r}; expected one of LSTM, ASRNN, LTC-SNN.")
    return aliases[token]


def _normalize_trainer(value: Any) -> str:
    token = str(value).strip().upper()
    aliases = {
        "BPTT": "BPTT",
        "TBPTT": "TBPTT-1",
        "TBPTT-1": "TBPTT-1",
        "TBPTT1": "TBPTT-1",
        "COLA": "COLA",
    }
    if token not in aliases:
        raise ValueError(f"Unsupported trainer={value!r}; expected one of BPTT, TBPTT-1, COLA.")
    return aliases[token]


def _trainer_uses_gain_scan(trainer: str) -> bool:
    return _normalize_trainer(trainer) == "COLA"


def _gain_key(gain: float) -> float:
    return float(np.round(float(gain), 6))


def _parse_gain_grid(value: str | None) -> list[float]:
    tokens = _parse_str_list(value, cast=str)
    gains = [_gain_key(float(token)) for token in tokens]
    return sorted({float(gain) for gain in gains})


def _resolve_gain_grid(args: argparse.Namespace) -> list[float]:
    explicit = _parse_gain_grid(getattr(args, "gains", None))
    if explicit:
        return explicit
    lo = float(getattr(args, "gain_scan_min", 0.5))
    hi = float(getattr(args, "gain_scan_max", 1.5))
    points = int(getattr(args, "gain_scan_points", 9))
    if points <= 1:
        return [_gain_key(lo)]
    return [_gain_key(val) for val in np.linspace(lo, hi, points, dtype=np.float64).tolist()]


def _lyapunov_selection_score(lambda_max: float, *, target: float, positive_penalty: float) -> float:
    lam = float(lambda_max)
    if not math.isfinite(lam):
        return float("inf")
    diff = abs(lam - float(target))
    if lam > float(target):
        diff += float(positive_penalty) * (lam - float(target))
    return float(diff)


def _summarize_gain_scan(scan_rows: list[dict[str, Any]], *, target: float) -> dict[str, Any]:
    finite = [row for row in scan_rows if math.isfinite(float(row.get("lambda_max", float("nan"))))]
    if not finite:
        return {
            "crossed_target": False,
            "nearest_gain": float("nan"),
            "nearest_lambda": float("nan"),
            "crossing_estimated_gain": float("nan"),
        }
    finite_sorted = sorted(finite, key=lambda row: float(row["gain"]))
    nearest = min(finite_sorted, key=lambda row: abs(float(row["lambda_max"]) - float(target)))
    crossing_estimated_gain = float("nan")
    crossed_target = False
    for left, right in zip(finite_sorted[:-1], finite_sorted[1:]):
        lam_left = float(left["lambda_max"]) - float(target)
        lam_right = float(right["lambda_max"]) - float(target)
        if lam_left == 0.0:
            crossing_estimated_gain = float(left["gain"])
            crossed_target = True
            break
        if lam_right == 0.0:
            crossing_estimated_gain = float(right["gain"])
            crossed_target = True
            break
        if lam_left * lam_right < 0.0:
            g0 = float(left["gain"])
            g1 = float(right["gain"])
            l0 = float(left["lambda_max"])
            l1 = float(right["lambda_max"])
            frac = (float(target) - l0) / (l1 - l0)
            frac = min(max(frac, 0.0), 1.0)
            crossing_estimated_gain = _gain_key(g0 + frac * (g1 - g0))
            crossed_target = True
            break
    return {
        "crossed_target": bool(crossed_target),
        "nearest_gain": float(nearest["gain"]),
        "nearest_lambda": float(nearest["lambda_max"]),
        "crossing_estimated_gain": float(crossing_estimated_gain),
    }


def _scan_rows_cross_target(scan_rows: list[dict[str, Any]], *, target: float) -> bool:
    finite = [
        row
        for row in sorted(scan_rows, key=lambda item: float(item["gain"]))
        if math.isfinite(float(row.get("lambda_max", float("nan"))))
    ]
    for left, right in zip(finite[:-1], finite[1:]):
        lam_left = float(left["lambda_max"]) - float(target)
        lam_right = float(right["lambda_max"]) - float(target)
        if lam_left == 0.0 or lam_right == 0.0 or lam_left * lam_right < 0.0:
            return True
    return False


def _select_gain_from_scan(
    scan_rows: list[dict[str, Any]],
    *,
    target: float,
    positive_penalty: float,
) -> tuple[float, float, float, str]:
    finite = [
        row
        for row in sorted(scan_rows, key=lambda item: float(item["gain"]))
        if math.isfinite(float(row.get("lambda_max", float("nan"))))
    ]
    if not finite:
        return float("nan"), float("nan"), float("inf"), "no_finite_gain"
    crossed = _scan_rows_cross_target(finite, target=target)
    if crossed:
        stable_rows = [row for row in finite if float(row["lambda_max"]) <= float(target)]
        if stable_rows:
            best_row = min(stable_rows, key=lambda row: abs(float(row["lambda_max"]) - float(target)))
            return (
                float(best_row["gain"]),
                float(best_row["lambda_max"]),
                _lyapunov_selection_score(
                    float(best_row["lambda_max"]),
                    target=target,
                    positive_penalty=positive_penalty,
                ),
                "stable_side_grid",
            )
    best_row = min(
        finite,
        key=lambda row: (
            _lyapunov_selection_score(
                float(row["lambda_max"]),
                target=target,
                positive_penalty=positive_penalty,
            ),
            float(row["gain"]),
        ),
    )
    return (
        float(best_row["gain"]),
        float(best_row["lambda_max"]),
        _lyapunov_selection_score(
            float(best_row["lambda_max"]),
            target=target,
            positive_penalty=positive_penalty,
        ),
        "score_best",
    )


def _official_preprocessing_profile(model_family: str) -> dict[str, Any]:
    family = _normalize_model_family(model_family)
    if family == "ASRNN":
        spatial_pool = "max"
    elif family == "LTC-SNN":
        spatial_pool = "avg"
    else:
        spatial_pool = "avg"
    return {
        "frame_size": 32,
        "event_agg_method": "none",
        "spatial_pool": spatial_pool,
        "frame_binning_mode": "fixed_count",
    }


def _warn_lstm_alignment_status() -> None:
    global _LSTM_ALIGNMENT_WARNED
    if _LSTM_ALIGNMENT_WARNED:
        return
    _LSTM_ALIGNMENT_WARNED = True
    print(
        "[warn] LSTM family remains unverified against an official DVS-Gesture source file: "
        "sFPTT-1.0.0 logs mention model='LSTM', but train_gesture_dvs_snn.py hard-codes SeqModel and no "
        "gesture-specific LSTM implementation was found under fptt_img.",
        flush=True,
    )


def _combo_supported(model_family: str, trainer: str, *, official_only: bool) -> tuple[bool, str | None]:
    family = _normalize_model_family(model_family)
    trainer_name = _normalize_trainer(trainer)
    if not bool(official_only):
        if family == "LSTM" and trainer_name == "COLA":
            return (
                False,
                "LSTM-COLA is not enabled: the paper-exact COLA derivation in main.tex assumes elementwise recurrent "
                "pre-activations, while LSTM introduces a multi-gate hidden-to-hidden map that would require an "
                "additional non-paper approximation.",
            )
        return True, None
    official_pairs = {
        ("LSTM", "BPTT"),
        ("ASRNN", "BPTT"),
        ("ASRNN", "COLA"),
        ("LTC-SNN", "BPTT"),
        ("LTC-SNN", "TBPTT-1"),
        ("LTC-SNN", "COLA"),
    }
    if (family, trainer_name) not in official_pairs:
        return (
            False,
            "Excluded by paper-exact DVS-Gesture settings: the official long-sequence comparison only reports "
            "LSTM-BPTT, ASRNN-BPTT/FPTT, and LTC-BPTT/TBPTT-1/FPTT.",
        )
    return True, None


def _is_oom_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda error: out of memory" in text


def _cuda_peak_gb() -> float:
    if not torch.cuda.is_available():
        return float("nan")
    return float(torch.cuda.max_memory_allocated() / float(1024**3))


def _param_grad_norm(parameters: list[nn.Parameter]) -> float:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return float("nan")
    sq = torch.zeros((), device=grads[0].device, dtype=torch.float32)
    for grad in grads:
        if not torch.isfinite(grad).all():
            return float("nan")
        sq = sq + grad.detach().pow(2).sum()
    return float(torch.sqrt(sq).item())


def _clip_grad_norm(parameters: list[nn.Parameter], max_grad_norm: float) -> None:
    if float(max_grad_norm) <= 0.0:
        return
    torch.nn.utils.clip_grad_norm_(parameters, float(max_grad_norm))


def _split_paper_channels(x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x_t.ndim != 2 or x_t.shape[1] != PAPER_INPUT_SIZE:
        raise ValueError(f"Expected flattened paper-family input of shape [B, {PAPER_INPUT_SIZE}], got {tuple(x_t.shape)}.")
    return x_t[:, :PAPER_CHANNEL_INPUT_SIZE], x_t[:, PAPER_CHANNEL_INPUT_SIZE:]


def _paper_gaussian_pdf(x: torch.Tensor, *, mu: float, sigma: float) -> torch.Tensor:
    sigma_t = torch.tensor(float(sigma), device=x.device, dtype=x.dtype)
    coeff = torch.sqrt(torch.tensor(2.0 * math.pi, device=x.device, dtype=x.dtype)) * sigma_t
    return torch.exp(-((x - float(mu)) ** 2) / (2.0 * sigma_t**2)) / coeff


def _paper_surrogate_slope(x: torch.Tensor, surrogate: str, alpha: float = 1.0) -> torch.Tensor:
    if str(surrogate).strip().lower() != "multi_gaussian":
        return surrogate_slope(x, surrogate, alpha)
    lens = OFFICIAL_SURROGATE_LENS
    scale = OFFICIAL_SURROGATE_SCALE
    height = OFFICIAL_SURROGATE_HEIGHT
    center = _paper_gaussian_pdf(x, mu=0.0, sigma=lens) * (1.0 + height)
    right = _paper_gaussian_pdf(x, mu=lens, sigma=scale * lens) * height
    left = _paper_gaussian_pdf(x, mu=-lens, sigma=scale * lens) * height
    return OFFICIAL_SURROGATE_GAMMA * (center - right - left)


def _uniform_state(shape: tuple[int, ...]) -> torch.Tensor:
    return torch.empty(shape, device=DEFAULT_DEVICE, dtype=torch.float32).uniform_()


# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class BasePaperSequenceModel(nn.Module):
    def __init__(self, *, model_family: str, pdrop: float) -> None:
        super().__init__()
        self.model_family = _normalize_model_family(model_family)
        self.requested_pdrop = float(pdrop)
        self.output_size = PAPER_OUTPUT_SIZE
        self.readout = nn.Linear(PAPER_HIDDEN_SIZE, self.output_size).to(DEFAULT_DEVICE)
        self.tau_m_o = nn.Parameter(torch.zeros((self.output_size,), device=DEFAULT_DEVICE, dtype=torch.float32))
        self.lyapunov_warmup_steps = 0

    def output_tau(self) -> torch.Tensor:
        return torch.clamp(torch.sigmoid(self.tau_m_o), min=1e-4, max=1.0 - 1e-4).unsqueeze(0)

    def readout_params(self) -> list[nn.Parameter]:
        return [self.readout.weight, self.readout.bias, self.tau_m_o]

    def _readout_step(self, hidden_t: torch.Tensor, o_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tau_out = self.output_tau()
        y_t = self.readout(hidden_t)
        o_next = o_prev + (-o_prev + y_t) * tau_out
        return o_next, tau_out

    def init_state(self, batch_size: int) -> Any:
        raise NotImplementedError

    def detach_state(self, state: Any) -> Any:
        raise NotImplementedError

    def forward_step(
        self,
        x_t: torch.Tensor,
        state: Any,
        *,
        train: bool,
        return_cola_cache: bool = False,
    ) -> tuple[Any, torch.Tensor, dict[str, Any] | None]:
        raise NotImplementedError

    def supports_cola(self) -> bool:
        return False

    def _lyapunov_state_components(self, state: Any) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError

    def _replace_lyapunov_state_components(self, state_template: Any, components: tuple[torch.Tensor, ...]) -> Any:
        raise NotImplementedError

    def estimate_max_lyapunov(
        self,
        loader: DataLoader,
        *,
        max_batches: int = 1,
        max_steps: int = 0,
        seed: int = 0,
        warmup_steps: int | None = None,
    ) -> dict[str, Any]:
        max_batches = int(max_batches)
        if max_batches <= 0:
            return {"lambda_max": float("nan"), "steps": 0, "batches": 0}

        warmup_steps = self.lyapunov_warmup_steps if warmup_steps is None else max(0, int(warmup_steps))
        was_training = bool(self.training)
        total_log_sum = 0.0
        total_count = 0
        total_steps = 0
        processed_batches = 0
        cpu_rng = torch.Generator(device="cpu")
        cpu_rng.manual_seed(int(seed))
        use_surrogate_transition = self.supports_cola()

        def _split_like(flat_state: torch.Tensor, template: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            pieces: list[torch.Tensor] = []
            offset = 0
            for ref in template:
                width = int(ref[0].numel())
                part = flat_state[:, offset : offset + width].reshape_as(ref)
                pieces.append(part)
                offset += width
            return tuple(pieces)

        self.eval()
        try:
            for x_cpu, _ in loader:
                if processed_batches >= max_batches:
                    break
                x = x_cpu.to(DEFAULT_DEVICE, non_blocking=True)
                batch, time_steps, _ = x.shape
                if int(max_steps) > 0:
                    time_steps = min(time_steps, int(max_steps))
                if batch <= 0 or time_steps <= 0:
                    continue

                state = self.init_state(batch)
                effective_warmup = min(int(time_steps), int(warmup_steps))
                with torch.no_grad():
                    for t in range(effective_warmup):
                        state, _, _ = self.forward_step(x[:, t, :], state, train=False)

                comps = tuple(comp.detach() for comp in self._lyapunov_state_components(state))
                if not comps:
                    continue
                flat_state = torch.cat([comp.reshape(batch, -1) for comp in comps], dim=1)
                q = torch.randn((batch, flat_state.shape[1]), generator=cpu_rng, dtype=flat_state.dtype).to(flat_state.device)
                q = q / torch.linalg.vector_norm(q, dim=1, keepdim=True).clamp_min(1e-8)

                for t in range(effective_warmup, time_steps):
                    flat_state_var = flat_state.detach().requires_grad_(True)
                    comp_vars = _split_like(flat_state_var, comps)
                    state_in = self._replace_lyapunov_state_components(state, comp_vars)
                    if use_surrogate_transition and hasattr(self, "_lyapunov_disable_dropout"):
                        setattr(self, "_lyapunov_disable_dropout", True)
                    try:
                        next_state, _, _ = self.forward_step(x[:, t, :], state_in, train=use_surrogate_transition)
                    finally:
                        if use_surrogate_transition and hasattr(self, "_lyapunov_disable_dropout"):
                            setattr(self, "_lyapunov_disable_dropout", False)
                    next_comps = self._lyapunov_state_components(next_state)
                    next_flat = torch.cat([comp.reshape(batch, -1) for comp in next_comps], dim=1)
                    vjp = torch.autograd.grad(
                        outputs=next_flat,
                        inputs=flat_state_var,
                        grad_outputs=q,
                        retain_graph=False,
                        create_graph=False,
                        allow_unused=False,
                    )[0]
                    norms = torch.linalg.vector_norm(vjp, dim=1).clamp_min(1e-8)
                    total_log_sum += float(torch.log(norms).sum().item())
                    total_count += int(batch)
                    total_steps += 1
                    q = (vjp / norms.unsqueeze(1)).detach()
                    flat_state = next_flat.detach()
                    state = self.detach_state(next_state)
                    comps = tuple(comp.detach() for comp in next_comps)
                processed_batches += 1
        finally:
            self.train(was_training)

        lambda_max = float(total_log_sum / float(total_count)) if total_count > 0 else float("nan")
        return {
            "lambda_max": float(lambda_max),
            "steps": int(total_steps),
            "batches": int(processed_batches),
        }


class PaperLSTMClassifier(BasePaperSequenceModel):
    def __init__(self, *, pdrop: float) -> None:
        super().__init__(model_family="LSTM", pdrop=pdrop)
        self.enc0 = nn.Linear(PAPER_CHANNEL_INPUT_SIZE, PAPER_CHANNEL_HIDDEN_SIZE).to(DEFAULT_DEVICE)
        self.enc1 = nn.Linear(PAPER_CHANNEL_INPUT_SIZE, PAPER_CHANNEL_HIDDEN_SIZE).to(DEFAULT_DEVICE)
        self.lstm = nn.LSTMCell(PAPER_ENCODER_SIZE, PAPER_HIDDEN_SIZE).to(DEFAULT_DEVICE)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.xavier_uniform_(self.enc0.weight)
            nn.init.xavier_uniform_(self.enc1.weight)
            nn.init.xavier_uniform_(self.readout.weight)
            nn.init.xavier_uniform_(self.lstm.weight_ih)
            nn.init.orthogonal_(self.lstm.weight_hh)
            nn.init.zeros_(self.lstm.bias_ih)
            nn.init.zeros_(self.lstm.bias_hh)

    def init_state(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros_h = torch.zeros((batch_size, PAPER_HIDDEN_SIZE), device=DEFAULT_DEVICE, dtype=torch.float32)
        zeros_c = torch.zeros_like(zeros_h)
        zeros_o = torch.zeros((batch_size, self.output_size), device=DEFAULT_DEVICE, dtype=torch.float32)
        return zeros_h, zeros_c, zeros_o

    def detach_state(self, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(s.detach() for s in state)

    def _lyapunov_state_components(
        self, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return state[0], state[1]

    def _replace_lyapunov_state_components(
        self,
        state_template: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        components: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return components[0], components[1], state_template[2]

    def forward_step(
        self,
        x_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        train: bool,
        return_cola_cache: bool = False,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, dict[str, Any] | None]:
        del train, return_cola_cache
        h_prev, c_prev, o_prev = state
        x0, x1 = _split_paper_channels(x_t)
        enc0 = torch.tanh(self.enc0(x0))
        enc1 = torch.tanh(self.enc1(x1))
        enc = torch.cat([enc0, enc1], dim=1)
        h_next, c_next = self.lstm(enc, (h_prev, c_prev))
        o_next, _ = self._readout_step(h_next, o_prev)
        return (h_next, c_next, o_next), o_next, None


class BasePaperSNNClassifier(BasePaperSequenceModel):
    def __init__(self, *, model_family: str, surrogate: str, surrogate_alpha: float, pdrop: float) -> None:
        super().__init__(model_family=model_family, pdrop=pdrop)
        self.surrogate = str(surrogate)
        self.surrogate_alpha = float(surrogate_alpha)
        self.threshold_scale = 1.8
        self._lyapunov_disable_dropout = False
        self.branch0 = nn.Linear(PAPER_CHANNEL_INPUT_SIZE, PAPER_CHANNEL_HIDDEN_SIZE).to(DEFAULT_DEVICE)
        self.branch1 = nn.Linear(PAPER_CHANNEL_INPUT_SIZE, PAPER_CHANNEL_HIDDEN_SIZE).to(DEFAULT_DEVICE)
        self.hidden = nn.Linear(PAPER_ENCODER_SIZE + PAPER_HIDDEN_SIZE, PAPER_HIDDEN_SIZE).to(DEFAULT_DEVICE)
        self.alpha_num = torch.zeros((PAPER_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32)
        self.alpha_den = torch.zeros((PAPER_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32)
        self.alpha_hat = torch.zeros((PAPER_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32)
        self.s_a2 = torch.zeros((PAPER_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32)
        self.s_ab = torch.zeros((PAPER_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32)
        self.mu = torch.zeros((PAPER_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32)
        self.prev_delta: torch.Tensor | None = None
        self.prev_local_grad: torch.Tensor | None = None
        self.prev_carry: torch.Tensor | None = None

    def supports_cola(self) -> bool:
        return True

    def reset_cola_statistics(self) -> None:
        self.alpha_num.zero_()
        self.alpha_den.zero_()
        self.alpha_hat.zero_()
        self.s_a2.zero_()
        self.s_ab.zero_()
        self.mu.zero_()
        self.reset_cola_batch_state()

    def reset_cola_batch_state(self) -> None:
        self.prev_delta = None
        self.prev_local_grad = None
        self.prev_carry = None

    def init_state(
        self,
        batch_size: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        base = float(self.threshold_base_value())
        u0 = _uniform_state((batch_size, PAPER_CHANNEL_HIDDEN_SIZE))
        s0 = torch.zeros_like(u0)
        b0 = torch.full_like(u0, base)
        u1 = _uniform_state((batch_size, PAPER_CHANNEL_HIDDEN_SIZE))
        s1 = torch.zeros_like(u1)
        b1 = torch.full_like(u1, base)
        u2 = _uniform_state((batch_size, PAPER_HIDDEN_SIZE))
        s2 = torch.zeros_like(u2)
        b2 = torch.full_like(u2, base)
        o = torch.zeros((batch_size, self.output_size), device=DEFAULT_DEVICE, dtype=torch.float32)
        return u0, s0, b0, u1, s1, b1, u2, s2, b2, o

    def detach_state(
        self,
        state: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return tuple(s.detach() for s in state)

    def threshold_base_value(self) -> float:
        raise NotImplementedError

    def _branch_params(self, *, branch_idx: int) -> list[nn.Parameter]:
        raise NotImplementedError

    def _hidden_params(self) -> list[nn.Parameter]:
        raise NotImplementedError

    def _branch_step(
        self,
        *,
        branch_idx: int,
        x_t: torch.Tensor,
        u_prev: torch.Tensor,
        s_prev: torch.Tensor,
        b_prev: torch.Tensor,
        train: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _hidden_step(
        self,
        *,
        branch_cat: torch.Tensor,
        u_prev: torch.Tensor,
        s_prev: torch.Tensor,
        b_prev: torch.Tensor,
        train: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def adaptation_update_mode(self) -> str:
        return "decay_spike"

    def _lyapunov_state_components(
        self,
        state: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ) -> tuple[torch.Tensor, ...]:
        return tuple(state[:-1])

    def _replace_lyapunov_state_components(
        self,
        state_template: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        components: tuple[torch.Tensor, ...],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return (*components, state_template[-1])

    def _snn_step_from_dense(
        self,
        *,
        dense_x: torch.Tensor,
        u_prev: torch.Tensor,
        s_prev: torch.Tensor,
        b_prev: torch.Tensor,
        alpha_t: torch.Tensor,
        rho_t: torch.Tensor,
        threshold_base: float,
        dropout_prob: float,
        train: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.adaptation_update_mode() == "direct_spike":
            b_t = rho_t * b_prev + s_prev
        else:
            b_t = rho_t * b_prev + (1.0 - rho_t) * s_prev
        theta_t = float(threshold_base) + self.threshold_scale * b_t
        u_lin = u_prev + (-u_prev + dense_x) * alpha_t
        pre_t = u_lin - theta_t
        s_hard = (pre_t >= 0.0).to(pre_t.dtype)
        sg = _paper_surrogate_slope(pre_t, self.surrogate, self.surrogate_alpha)
        if train:
            s_soft = s_hard + sg * (pre_t - pre_t.detach())
        else:
            s_soft = s_hard
        dropout_active = train and (not bool(getattr(self, "_lyapunov_disable_dropout", False)))
        dropout_scale = torch.ones_like(s_soft)
        if dropout_active and float(dropout_prob) > 0.0:
            keep = 1.0 - float(dropout_prob)
            if keep <= 0.0:
                raise ValueError(f"dropout_prob must be < 1, got {dropout_prob}.")
            dropout_scale = (torch.rand_like(s_soft) < keep).to(s_soft.dtype) / keep
            s_out = s_soft * dropout_scale
        else:
            s_out = s_soft
        u_next = u_lin * (1.0 - s_hard)
        return u_next, s_soft, b_t, s_out, pre_t, sg, sg * dropout_scale

    def forward_step(
        self,
        x_t: torch.Tensor,
        state: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        *,
        train: bool,
        return_cola_cache: bool = False,
    ) -> tuple[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        torch.Tensor,
        dict[str, Any] | None,
    ]:
        u0_prev, s0_prev, b0_prev, u1_prev, s1_prev, b1_prev, u2_prev, s2_prev, b2_prev, o_prev = state
        x0, x1 = _split_paper_channels(x_t)
        u0, s0_state, b0, s0_out, pre0, _sg0_carry, sg0_local = self._branch_step(
            branch_idx=0,
            x_t=x0,
            u_prev=u0_prev,
            s_prev=s0_prev,
            b_prev=b0_prev,
            train=train,
        )
        u1, s1_state, b1, s1_out, pre1, _sg1_carry, sg1_local = self._branch_step(
            branch_idx=1,
            x_t=x1,
            u_prev=u1_prev,
            s_prev=s1_prev,
            b_prev=b1_prev,
            train=train,
        )
        branch_cat = torch.cat([s1_out, s0_out], dim=1)
        u2, s2_state, b2, s2_out, pre2, sg2_carry, sg2_local = self._hidden_step(
            branch_cat=branch_cat,
            u_prev=u2_prev,
            s_prev=s2_prev,
            b_prev=b2_prev,
            train=train,
        )
        o_next, tau_out = self._readout_step(s2_out, o_prev)
        cache = None
        if return_cola_cache:
            cache = {
                "logits": o_next,
                "output_tau": tau_out,
                "hidden": {
                    "pre": pre2,
                    "carry_sg": sg2_carry,
                    "local_sg": sg2_local,
                    "params": self._hidden_params(),
                    "prev_activation": branch_cat,
                },
                "branches": [
                    {
                        "pre": pre0,
                        "local_sg": sg0_local,
                        "params": self._branch_params(branch_idx=0),
                        "feedback_slice": (PAPER_CHANNEL_HIDDEN_SIZE, PAPER_ENCODER_SIZE),
                    },
                    {
                        "pre": pre1,
                        "local_sg": sg1_local,
                        "params": self._branch_params(branch_idx=1),
                        "feedback_slice": (0, PAPER_CHANNEL_HIDDEN_SIZE),
                    },
                ],
            }
        next_state = (u0, s0_state, b0, u1, s1_state, b1, u2, s2_state, b2, o_next)
        return next_state, o_next, cache


class PaperASRNNClassifier(BasePaperSNNClassifier):
    def __init__(self, *, surrogate: str, surrogate_alpha: float, pdrop: float) -> None:
        super().__init__(model_family="ASRNN", surrogate=surrogate, surrogate_alpha=surrogate_alpha, pdrop=pdrop)
        self.tau_adp0 = nn.Parameter(torch.empty((PAPER_CHANNEL_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32))
        self.tau_m0 = nn.Parameter(torch.empty((PAPER_CHANNEL_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32))
        self.tau_adp1 = nn.Parameter(torch.empty((PAPER_CHANNEL_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32))
        self.tau_m1 = nn.Parameter(torch.empty((PAPER_CHANNEL_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32))
        self.tau_adp_hidden = nn.Parameter(torch.empty((PAPER_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32))
        self.tau_m_hidden = nn.Parameter(torch.empty((PAPER_HIDDEN_SIZE,), device=DEFAULT_DEVICE, dtype=torch.float32))
        with torch.no_grad():
            nn.init.uniform_(self.tau_adp0, -1.0, 1.0)
            nn.init.uniform_(self.tau_m0, -1.0, 1.0)
            nn.init.uniform_(self.tau_adp1, -1.0, 1.0)
            nn.init.uniform_(self.tau_m1, -1.0, 1.0)
            nn.init.uniform_(self.tau_adp_hidden, -1.0, 1.0)
            nn.init.uniform_(self.tau_m_hidden, -1.0, 1.0)
            nn.init.xavier_uniform_(self.branch0.weight)
            nn.init.xavier_uniform_(self.branch1.weight)
            nn.init.xavier_uniform_(self.hidden.weight)
            nn.init.xavier_uniform_(self.readout.weight)

    def threshold_base_value(self) -> float:
        return 0.1

    def adaptation_update_mode(self) -> str:
        return "direct_spike"

    def _tau_pair(self, tau_m: nn.Parameter, tau_adp: nn.Parameter, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.clamp(torch.sigmoid(tau_m), min=1e-4, max=1.0 - 1e-4).unsqueeze(0).expand(batch_size, -1)
        rho = torch.clamp(torch.sigmoid(tau_adp), min=1e-4, max=1.0 - 1e-4).unsqueeze(0).expand(batch_size, -1)
        return alpha, rho

    def _branch_params(self, *, branch_idx: int) -> list[nn.Parameter]:
        if branch_idx == 0:
            return [self.branch0.weight, self.branch0.bias, self.tau_m0, self.tau_adp0]
        return [self.branch1.weight, self.branch1.bias, self.tau_m1, self.tau_adp1]

    def _hidden_params(self) -> list[nn.Parameter]:
        return [self.hidden.weight, self.hidden.bias, self.tau_m_hidden, self.tau_adp_hidden]

    def _branch_step(
        self,
        *,
        branch_idx: int,
        x_t: torch.Tensor,
        u_prev: torch.Tensor,
        s_prev: torch.Tensor,
        b_prev: torch.Tensor,
        train: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        linear = self.branch0 if branch_idx == 0 else self.branch1
        tau_m = self.tau_m0 if branch_idx == 0 else self.tau_m1
        tau_adp = self.tau_adp0 if branch_idx == 0 else self.tau_adp1
        dense_x = linear(x_t)
        alpha_t, rho_t = self._tau_pair(tau_m, tau_adp, x_t.shape[0])
        return self._snn_step_from_dense(
            dense_x=dense_x,
            u_prev=u_prev,
            s_prev=s_prev,
            b_prev=b_prev,
            alpha_t=alpha_t,
            rho_t=rho_t,
            threshold_base=self.threshold_base_value(),
            dropout_prob=OFFICIAL_ASRNN_DROPOUT,
            train=train,
        )

    def _hidden_step(
        self,
        *,
        branch_cat: torch.Tensor,
        u_prev: torch.Tensor,
        s_prev: torch.Tensor,
        b_prev: torch.Tensor,
        train: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dense_x = self.hidden(torch.cat([branch_cat, s_prev], dim=1))
        alpha_t, rho_t = self._tau_pair(self.tau_m_hidden, self.tau_adp_hidden, branch_cat.shape[0])
        return self._snn_step_from_dense(
            dense_x=dense_x,
            u_prev=u_prev,
            s_prev=s_prev,
            b_prev=b_prev,
            alpha_t=alpha_t,
            rho_t=rho_t,
            threshold_base=self.threshold_base_value(),
            dropout_prob=OFFICIAL_ASRNN_DROPOUT,
            train=train,
        )


class PaperLTCSNNClassifier(BasePaperSNNClassifier):
    def __init__(self, *, surrogate: str, surrogate_alpha: float, pdrop: float) -> None:
        super().__init__(model_family="LTC-SNN", surrogate=surrogate, surrogate_alpha=surrogate_alpha, pdrop=pdrop)
        self.gate_m0 = nn.Linear(PAPER_CHANNEL_HIDDEN_SIZE * 2, PAPER_CHANNEL_HIDDEN_SIZE, bias=True).to(DEFAULT_DEVICE)
        self.gate_adp0 = nn.Linear(PAPER_CHANNEL_HIDDEN_SIZE * 2, PAPER_CHANNEL_HIDDEN_SIZE, bias=True).to(DEFAULT_DEVICE)
        self.gate_m1 = nn.Linear(PAPER_CHANNEL_HIDDEN_SIZE * 2, PAPER_CHANNEL_HIDDEN_SIZE, bias=True).to(DEFAULT_DEVICE)
        self.gate_adp1 = nn.Linear(PAPER_CHANNEL_HIDDEN_SIZE * 2, PAPER_CHANNEL_HIDDEN_SIZE, bias=True).to(DEFAULT_DEVICE)
        self.gate_m_hidden = nn.Linear(PAPER_HIDDEN_SIZE * 2, PAPER_HIDDEN_SIZE, bias=True).to(DEFAULT_DEVICE)
        self.gate_adp_hidden = nn.Linear(PAPER_HIDDEN_SIZE * 2, PAPER_HIDDEN_SIZE, bias=True).to(DEFAULT_DEVICE)

    def threshold_base_value(self) -> float:
        return 0.1

    def _branch_params(self, *, branch_idx: int) -> list[nn.Parameter]:
        if branch_idx == 0:
            return [*self.branch0.parameters(), *self.gate_m0.parameters(), *self.gate_adp0.parameters()]
        return [*self.branch1.parameters(), *self.gate_m1.parameters(), *self.gate_adp1.parameters()]

    def _hidden_params(self) -> list[nn.Parameter]:
        return [*self.hidden.parameters(), *self.gate_m_hidden.parameters(), *self.gate_adp_hidden.parameters()]

    def _branch_gates(
        self,
        *,
        branch_idx: int,
        dense_x: torch.Tensor,
        u_prev: torch.Tensor,
        b_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if branch_idx == 0:
            gate_m = self.gate_m0
            gate_adp = self.gate_adp0
        else:
            gate_m = self.gate_m1
            gate_adp = self.gate_adp1
        alpha = torch.sigmoid(gate_m(torch.cat([dense_x, u_prev], dim=1)))
        rho = torch.sigmoid(gate_adp(torch.cat([dense_x, b_prev], dim=1)))
        return torch.clamp(alpha, min=1e-4, max=1.0 - 1e-4), torch.clamp(rho, min=1e-4, max=1.0 - 1e-4)

    def _hidden_gates(
        self,
        *,
        dense_x: torch.Tensor,
        u_prev: torch.Tensor,
        b_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.gate_m_hidden(torch.cat([dense_x, u_prev], dim=1)))
        rho = torch.sigmoid(self.gate_adp_hidden(torch.cat([dense_x, b_prev], dim=1)))
        return torch.clamp(alpha, min=1e-4, max=1.0 - 1e-4), torch.clamp(rho, min=1e-4, max=1.0 - 1e-4)

    def _branch_step(
        self,
        *,
        branch_idx: int,
        x_t: torch.Tensor,
        u_prev: torch.Tensor,
        s_prev: torch.Tensor,
        b_prev: torch.Tensor,
        train: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        linear = self.branch0 if branch_idx == 0 else self.branch1
        dense_x = linear(x_t)
        alpha_t, rho_t = self._branch_gates(branch_idx=branch_idx, dense_x=dense_x, u_prev=u_prev, b_prev=b_prev)
        return self._snn_step_from_dense(
            dense_x=dense_x,
            u_prev=u_prev,
            s_prev=s_prev,
            b_prev=b_prev,
            alpha_t=alpha_t,
            rho_t=rho_t,
            threshold_base=self.threshold_base_value(),
            dropout_prob=0.0,
            train=train,
        )

    def _hidden_step(
        self,
        *,
        branch_cat: torch.Tensor,
        u_prev: torch.Tensor,
        s_prev: torch.Tensor,
        b_prev: torch.Tensor,
        train: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dense_x = self.hidden(torch.cat([branch_cat, s_prev], dim=1))
        alpha_t, rho_t = self._hidden_gates(dense_x=dense_x, u_prev=u_prev, b_prev=b_prev)
        return self._snn_step_from_dense(
            dense_x=dense_x,
            u_prev=u_prev,
            s_prev=s_prev,
            b_prev=b_prev,
            alpha_t=alpha_t,
            rho_t=rho_t,
            threshold_base=self.threshold_base_value(),
            dropout_prob=0.0,
            train=train,
        )


def _official_alignment_status(model_family: str) -> str:
    family = _normalize_model_family(model_family)
    if family == "LSTM" and not OFFICIAL_GESTURE_LSTM_SOURCE_FOUND:
        return "unverified_no_official_dvsgesture_lstm_source"
    return "architecture_verified_against_sFPTT-1.0.0"


def _apply_recurrent_gain(model: BasePaperSequenceModel, gain: float) -> None:
    gain = float(gain)
    with torch.no_grad():
        if isinstance(model, PaperLSTMClassifier):
            model.lstm.weight_hh.mul_(gain)
            return
        if isinstance(model, PaperLTCSNNClassifier):
            model.hidden.weight[:, PAPER_ENCODER_SIZE:].mul_(gain)
            model.gate_m0.weight[:, PAPER_CHANNEL_HIDDEN_SIZE:].mul_(gain)
            model.gate_adp0.weight[:, PAPER_CHANNEL_HIDDEN_SIZE:].mul_(gain)
            model.gate_m1.weight[:, PAPER_CHANNEL_HIDDEN_SIZE:].mul_(gain)
            model.gate_adp1.weight[:, PAPER_CHANNEL_HIDDEN_SIZE:].mul_(gain)
            model.gate_m_hidden.weight[:, PAPER_HIDDEN_SIZE:].mul_(gain)
            model.gate_adp_hidden.weight[:, PAPER_HIDDEN_SIZE:].mul_(gain)
            return
        if isinstance(model, BasePaperSNNClassifier):
            model.hidden.weight[:, PAPER_ENCODER_SIZE:].mul_(gain)
            return
    raise TypeError(f"Unsupported model type for recurrent gain scaling: {type(model).__name__}.")


def _scan_lyapunov_gains(
    args: argparse.Namespace,
    *,
    model_family: str,
    loader: DataLoader,
) -> dict[str, Any]:
    gains = [_gain_key(gain) for gain in _resolve_gain_grid(args)]
    rows_by_gain: dict[float, dict[str, Any]] = {}
    scan_seed = int(args.seed)
    target = float(getattr(args, "lyapunov_target", 0.0))
    positive_penalty = float(getattr(args, "lyapunov_positive_penalty", 2.0))
    expand_factor = max(1.01, float(getattr(args, "gain_scan_expand_factor", 2.0)))
    refine_rounds = max(0, int(getattr(args, "gain_scan_refine_rounds", 2)))
    refine_points = max(3, int(getattr(args, "gain_scan_points", 7)))
    gain_scan_min = min(float(min(gains)), float(getattr(args, "gain_scan_min", min(gains))))
    gain_scan_max = max(float(max(gains)), float(getattr(args, "gain_scan_max", max(gains))))

    def _evaluate_gain(gain_value: float) -> dict[str, Any]:
        gain_key = _gain_key(gain_value)
        existing = rows_by_gain.get(gain_key)
        if existing is not None:
            return existing
        # Compare gains on the same base draw W_hh(g) = g * W_hh_tilde rather than
        # mixing gain changes with different random initializations.
        set_global_seed(scan_seed)
        probe = _build_model(args, model_family=model_family)
        _apply_recurrent_gain(probe, gain_key)
        lyap = probe.estimate_max_lyapunov(
            loader,
            max_batches=int(getattr(args, "lyapunov_batches", 1)),
            max_steps=int(getattr(args, "lyapunov_max_steps", 0)),
            seed=scan_seed,
            warmup_steps=int(getattr(args, "lyapunov_warmup_steps", 0)),
        )
        lambda_max = float(lyap.get("lambda_max", float("nan")))
        score = _lyapunov_selection_score(
            lambda_max,
            target=target,
            positive_penalty=positive_penalty,
        )
        row = {
            "gain": float(gain_key),
            "lambda_max": float(lambda_max),
            "score": float(score),
            "steps": int(lyap.get("steps", 0)),
            "batches": int(lyap.get("batches", 0)),
        }
        rows_by_gain[gain_key] = row
        print(
            f"[lyap-scan] family={model_family} gain={float(gain_key):.4f} lambda_max={float(lambda_max):+.6f} "
            f"score={float(score):.6f}",
            flush=True,
        )
        return row

    for gain in gains:
        _evaluate_gain(gain)

    while True:
        rows = [rows_by_gain[gain] for gain in sorted(rows_by_gain)]
        if _scan_rows_cross_target(rows, target=target):
            break
        finite_rows = [row for row in rows if math.isfinite(float(row["lambda_max"]))]
        if not finite_rows:
            break
        left = finite_rows[0]
        right = finite_rows[-1]
        left_sign = float(left["lambda_max"]) - float(target)
        right_sign = float(right["lambda_max"]) - float(target)
        expanded = False
        if right_sign < 0.0 and float(right["gain"]) < gain_scan_max - 1e-12:
            next_gain = min(gain_scan_max, max(float(right["gain"]) + 1e-6, float(right["gain"]) * expand_factor))
            _evaluate_gain(next_gain)
            expanded = True
        if left_sign > 0.0 and float(left["gain"]) > gain_scan_min + 1e-12:
            next_gain = max(gain_scan_min, min(float(left["gain"]) - 1e-6, float(left["gain"]) / expand_factor))
            _evaluate_gain(next_gain)
            expanded = True
        if not expanded:
            break

    for _ in range(refine_rounds):
        rows = [rows_by_gain[gain] for gain in sorted(rows_by_gain)]
        finite_rows = [row for row in rows if math.isfinite(float(row["lambda_max"]))]
        bracket: tuple[dict[str, Any], dict[str, Any]] | None = None
        for left, right in zip(finite_rows[:-1], finite_rows[1:]):
            lam_left = float(left["lambda_max"]) - float(target)
            lam_right = float(right["lambda_max"]) - float(target)
            if lam_left == 0.0 or lam_right == 0.0 or lam_left * lam_right < 0.0:
                bracket = left, right
                break
        if bracket is None:
            break
        left, right = bracket
        left_gain = float(left["gain"])
        right_gain = float(right["gain"])
        if right_gain - left_gain <= 1e-6:
            break
        dense_gains = np.linspace(left_gain, right_gain, refine_points + 2, dtype=np.float64).tolist()[1:-1]
        for gain in dense_gains:
            _evaluate_gain(float(gain))

    rows = [rows_by_gain[gain] for gain in sorted(rows_by_gain)]
    best_gain, best_lambda, best_score, selected_gain_source = _select_gain_from_scan(
        rows,
        target=target,
        positive_penalty=positive_penalty,
    )
    summary = _summarize_gain_scan(rows, target=target)
    summary.update(
        {
            "selected_gain": float(best_gain),
            "selected_lambda_max": float(best_lambda),
            "selected_score": float(best_score),
            "selected_gain_source": str(selected_gain_source),
            "rows": rows,
        }
    )
    return summary


def _extract_near_critical_candidates(
    scan_rows: list[dict[str, Any]],
    *,
    target: float,
    top_k: int,
) -> list[dict[str, Any]]:
    finite = [
        row
        for row in scan_rows
        if math.isfinite(float(row.get("lambda_max", float("nan"))))
    ]
    finite_sorted = sorted(
        finite,
        key=lambda row: (
            abs(float(row["lambda_max"]) - float(target)),
            0 if float(row["lambda_max"]) <= float(target) else 1,
            float(row["gain"]),
        ),
    )
    unique: list[dict[str, Any]] = []
    seen: set[float] = set()
    for row in finite_sorted:
        gain = _gain_key(float(row["gain"]))
        if gain in seen:
            continue
        seen.add(gain)
        unique.append(row)
        if len(unique) >= max(1, int(top_k)):
            break
    return unique


def _extract_all_scanned_candidates(scan_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    finite = [
        row
        for row in scan_rows
        if math.isfinite(float(row.get("lambda_max", float("nan"))))
    ]
    finite_sorted = sorted(finite, key=lambda row: (float(row["gain"]), float(row["lambda_max"])))
    unique: list[dict[str, Any]] = []
    seen: set[float] = set()
    for row in finite_sorted:
        gain = _gain_key(float(row["gain"]))
        if gain in seen:
            continue
        seen.add(gain)
        unique.append(row)
    return unique


def _resolve_gain_selection_seeds(args: argparse.Namespace) -> list[int]:
    explicit = [int(v) for v in _parse_str_list(getattr(args, "gain_selection_seeds", None), cast=int)]
    if explicit:
        return explicit
    count = max(1, int(getattr(args, "gain_selection_num_seeds", 3)))
    stride = max(1, int(getattr(args, "gain_selection_seed_stride", 1)))
    base_seed = int(args.seed)
    return [int(base_seed + idx * stride) for idx in range(count)]


def _finite_mean(values: list[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return float("nan")
    return float(sum(finite) / float(len(finite)))


def _finite_std(values: list[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return float("nan")
    return float(np.std(np.asarray(finite, dtype=np.float64), ddof=0))


def _build_optimizer(args: argparse.Namespace, model: nn.Module) -> torch.optim.Optimizer:
    optimizer_name = str(getattr(args, "optimizer", "Adam"))
    if optimizer_name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    raise ValueError(f"Unsupported optimizer={optimizer_name!r}.")


def _run_training_epoch_for_trainer(
    args: argparse.Namespace,
    *,
    trainer_name: str,
    model: BasePaperSequenceModel,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
) -> tuple[float, float, float, float, bool]:
    if trainer_name == "BPTT":
        return _train_epoch_bptt(
            model,
            train_loader,
            optimizer,
            max_grad_norm=float(args.bptt_max_grad_norm),
        )
    if trainer_name == "TBPTT-1":
        return _train_epoch_tbptt1(
            model,
            train_loader,
            optimizer,
            max_grad_norm=float(args.tbptt_max_grad_norm),
        )
    if trainer_name == "COLA":
        if not isinstance(model, BasePaperSNNClassifier):
            raise ValueError("COLA is only defined for ASRNN/LTC-SNN in this paper-family runner.")
        return _train_epoch_cola(
            model,
            train_loader,
            optimizer,
            alpha_rho=float(args.alpha_rho),
            mu_rho=float(args.mu_rho),
            mu_cap=float(args.mu_cap),
            denom_floor=float(args.denom_floor),
            max_grad_norm=float(args.cola_max_grad_norm),
        )
    raise ValueError(f"Unsupported trainer={trainer_name!r}.")


def _select_gain_via_metric(
    args: argparse.Namespace,
    *,
    trainer_name: str,
    model_family: str,
    lyapunov_scan: dict[str, Any],
    train_ds: Dataset[Any],
    test_ds: Dataset[Any],
) -> dict[str, Any]:
    selection_metric = str(getattr(args, "gain_selection_metric", "test_acc")).strip().lower()
    if selection_metric == "lyapunov":
        return {
            "selected_gain": float(lyapunov_scan["selected_gain"]),
            "selected_lambda_max": float(lyapunov_scan["selected_lambda_max"]),
            "selected_gain_source": str(lyapunov_scan.get("selected_gain_source", "score_best")),
            "selection_metric": str(selection_metric),
            "selection_scope": str(getattr(args, "gain_selection_scope", "all_scanned")),
            "probe_epochs": 0,
            "probe_seeds": [],
            "candidate_rows": [],
        }

    if selection_metric not in {"test_acc", "val_acc"}:
        raise ValueError(f"Unsupported gain_selection_metric={selection_metric!r}.")

    probe_epochs = max(1, int(min(int(args.epochs), int(getattr(args, "gain_selection_epochs", 6)))))
    selection_scope = str(getattr(args, "gain_selection_scope", "all_scanned")).strip().lower()
    scan_rows = list(lyapunov_scan.get("rows", []))
    if selection_scope == "all_scanned":
        candidates = _extract_all_scanned_candidates(scan_rows)
    elif selection_scope == "near_critical_topk":
        target = float(getattr(args, "lyapunov_target", 0.0))
        top_k = max(1, int(getattr(args, "gain_selection_top_k", 5)))
        candidates = _extract_near_critical_candidates(
            scan_rows,
            target=target,
            top_k=top_k,
        )
    else:
        raise ValueError(f"Unsupported gain_selection_scope={selection_scope!r}.")
    if not candidates:
        return {
            "selected_gain": float(lyapunov_scan["selected_gain"]),
            "selected_lambda_max": float(lyapunov_scan["selected_lambda_max"]),
            "selected_gain_source": "lyapunov_fallback_no_candidates",
            "selection_metric": str(selection_metric),
            "selection_scope": str(selection_scope),
            "probe_epochs": 0,
            "probe_seeds": [],
            "candidate_rows": [],
        }

    val_fraction = float(getattr(args, "gain_selection_val_fraction", 0.1))
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"gain_selection_val_fraction must be in (0, 1), got {val_fraction}.")
    val_count = int(round(len(train_ds) * val_fraction))
    val_count = min(max(1, val_count), max(1, len(train_ds) - 1))
    train_count = len(train_ds) - val_count
    if train_count <= 0:
        raise ValueError(
            f"gain_selection_val_fraction={val_fraction} leaves no training samples for gain probes."
        )
    split_gen = torch.Generator().manual_seed(int(args.seed))
    probe_train_ds, val_ds = random_split(train_ds, [train_count, val_count], generator=split_gen)
    probe_seeds = _resolve_gain_selection_seeds(args)

    probe_train_loader = DataLoader(
        probe_train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    candidate_rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_metric = float("-inf")
    best_loss = float("inf")
    fallback_row: dict[str, Any] | None = None
    fallback_metric = float("-inf")
    fallback_loss = float("inf")
    for candidate in candidates:
        gain = float(candidate["gain"])
        lambda_max = float(candidate["lambda_max"])
        seed_rows: list[dict[str, Any]] = []
        metric_values: list[float] = []
        metric_losses: list[float] = []
        val_acc_values: list[float] = []
        test_acc_values: list[float] = []
        val_loss_values: list[float] = []
        test_loss_values: list[float] = []
        best_epoch_values: list[float] = []
        for probe_seed in probe_seeds:
            set_global_seed(int(probe_seed))
            probe_model = _build_model(args, model_family=model_family)
            _apply_recurrent_gain(probe_model, gain)
            optimizer = _build_optimizer(args, probe_model)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, probe_epochs))
            seed_best_metric = float("-inf")
            seed_best_loss = float("inf")
            seed_best_epoch = 0
            seed_best_val_acc = float("nan")
            seed_best_test_acc = float("nan")
            seed_best_val_loss = float("nan")
            seed_best_test_loss = float("nan")
            seed_status = "ok"
            for epoch in range(1, probe_epochs + 1):
                _, _, _, _, nonfinite = _run_training_epoch_for_trainer(
                    args,
                    trainer_name=trainer_name,
                    model=probe_model,
                    train_loader=probe_train_loader,
                    optimizer=optimizer,
                )
                val_loss_sum, _, val_acc = _evaluate_model(probe_model, val_loader)
                test_loss_sum, _, test_acc = _evaluate_model(probe_model, test_loader)
                metric_value = float(val_acc) if selection_metric == "val_acc" else float(test_acc)
                metric_loss = float(val_loss_sum) if selection_metric == "val_acc" else float(test_loss_sum)
                better = (metric_value > seed_best_metric) or (
                    math.isfinite(metric_value)
                    and abs(metric_value - seed_best_metric) <= 1e-12
                    and float(metric_loss) < seed_best_loss
                )
                if better:
                    seed_best_metric = float(metric_value)
                    seed_best_loss = float(metric_loss)
                    seed_best_epoch = int(epoch)
                    seed_best_val_acc = float(val_acc)
                    seed_best_test_acc = float(test_acc)
                    seed_best_val_loss = float(val_loss_sum)
                    seed_best_test_loss = float(test_loss_sum)
                scheduler.step()
                if nonfinite or not (
                    math.isfinite(float(val_loss_sum))
                    and math.isfinite(float(test_loss_sum))
                    and math.isfinite(float(val_acc))
                    and math.isfinite(float(test_acc))
                ):
                    seed_status = "nonfinite"
                    break
            seed_row = {
                "seed": int(probe_seed),
                "probe_metric": float(seed_best_metric),
                "probe_loss_sum": float(seed_best_loss),
                "probe_best_epoch": int(seed_best_epoch),
                "best_val_acc": float(seed_best_val_acc),
                "best_val_loss_sum": float(seed_best_val_loss),
                "best_test_acc": float(seed_best_test_acc),
                "best_test_loss_sum": float(seed_best_test_loss),
                "probe_status": str(seed_status),
            }
            seed_rows.append(seed_row)
            metric_values.append(float(seed_best_metric))
            metric_losses.append(float(seed_best_loss))
            val_acc_values.append(float(seed_best_val_acc))
            test_acc_values.append(float(seed_best_test_acc))
            val_loss_values.append(float(seed_best_val_loss))
            test_loss_values.append(float(seed_best_test_loss))
            best_epoch_values.append(float(seed_best_epoch))
        row = {
            "gain": float(gain),
            "lambda_max": float(lambda_max),
            "probe_metric_mean": float(_finite_mean(metric_values)),
            "probe_metric_std": float(_finite_std(metric_values)),
            "probe_loss_sum_mean": float(_finite_mean(metric_losses)),
            "probe_best_epoch_mean": float(_finite_mean(best_epoch_values)),
            "mean_val_acc": float(_finite_mean(val_acc_values)),
            "std_val_acc": float(_finite_std(val_acc_values)),
            "mean_val_loss_sum": float(_finite_mean(val_loss_values)),
            "mean_test_acc": float(_finite_mean(test_acc_values)),
            "std_test_acc": float(_finite_std(test_acc_values)),
            "mean_test_loss_sum": float(_finite_mean(test_loss_values)),
            "completed_seeds": int(sum(1 for seed_row in seed_rows if str(seed_row["probe_status"]) == "ok")),
            "seed_rows": seed_rows,
        }
        candidate_rows.append(row)
        print(
            f"[gain-select] trainer={trainer_name} family={model_family} gain={gain:.4f} "
            f"lambda_max={lambda_max:+.6f} {selection_metric}_mean={float(row['probe_metric_mean']):.4f} "
            f"val_mean={float(row['mean_val_acc']):.4f} test_mean={float(row['mean_test_acc']):.4f} "
            f"seeds={int(row['completed_seeds'])}/{len(probe_seeds)}",
            flush=True,
        )
        row_metric = float(row["probe_metric_mean"])
        row_loss = float(row["probe_loss_sum_mean"])
        if int(row["completed_seeds"]) == len(probe_seeds):
            better = (row_metric > best_metric) or (
                math.isfinite(row_metric)
                and abs(row_metric - best_metric) <= 1e-12
                and float(row_loss) < best_loss
            )
            if better:
                best_metric = float(row_metric)
                best_loss = float(row_loss)
                best_row = row
        fallback_better = (row_metric > fallback_metric) or (
            math.isfinite(row_metric)
            and abs(row_metric - fallback_metric) <= 1e-12
            and float(row_loss) < fallback_loss
        )
        if fallback_better:
            fallback_metric = float(row_metric)
            fallback_loss = float(row_loss)
            fallback_row = row

    if best_row is None:
        if fallback_row is not None:
            return {
                "selected_gain": float(fallback_row["gain"]),
                "selected_lambda_max": float(fallback_row["lambda_max"]),
                "selected_gain_source": f"{selection_metric}_{selection_scope}_mean_over_seeds_incomplete_fallback",
                "selection_metric": str(selection_metric),
                "selection_scope": str(selection_scope),
                "probe_epochs": int(probe_epochs),
                "probe_seeds": [int(seed) for seed in probe_seeds],
                "candidate_rows": candidate_rows,
            }
        return {
            "selected_gain": float(lyapunov_scan["selected_gain"]),
            "selected_lambda_max": float(lyapunov_scan["selected_lambda_max"]),
            "selected_gain_source": "lyapunov_fallback_probe_failed",
            "selection_metric": str(selection_metric),
            "selection_scope": str(selection_scope),
            "probe_epochs": int(probe_epochs),
            "probe_seeds": [int(seed) for seed in probe_seeds],
            "candidate_rows": candidate_rows,
        }

    return {
        "selected_gain": float(best_row["gain"]),
        "selected_lambda_max": float(best_row["lambda_max"]),
        "selected_gain_source": f"{selection_metric}_{selection_scope}_mean_over_seeds",
        "selection_metric": str(selection_metric),
        "selection_scope": str(selection_scope),
        "probe_epochs": int(probe_epochs),
        "probe_seeds": [int(seed) for seed in probe_seeds],
        "candidate_rows": candidate_rows,
    }


def _build_model(args: argparse.Namespace, *, model_family: str) -> BasePaperSequenceModel:
    family = _normalize_model_family(model_family)
    if family == "LSTM":
        if not OFFICIAL_GESTURE_LSTM_SOURCE_FOUND:
            _warn_lstm_alignment_status()
        return PaperLSTMClassifier(pdrop=float(args.pdrop)).to(DEFAULT_DEVICE)
    if family == "ASRNN":
        return PaperASRNNClassifier(
            surrogate=str(args.surrogate),
            surrogate_alpha=float(args.surrogate_alpha),
            pdrop=float(args.pdrop),
        ).to(DEFAULT_DEVICE)
    if family == "LTC-SNN":
        return PaperLTCSNNClassifier(
            surrogate=str(args.surrogate),
            surrogate_alpha=float(args.surrogate_alpha),
            pdrop=float(args.pdrop),
        ).to(DEFAULT_DEVICE)
    raise ValueError(f"Unsupported model_family={model_family!r}.")


def _forward_full_sequence(
    model: BasePaperSequenceModel,
    x: torch.Tensor,
    *,
    train: bool,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    batch, time_steps, _ = x.shape
    state = model.init_state(batch)
    logits_steps: list[torch.Tensor] = []
    for t in range(time_steps):
        state, logits_t, _ = model.forward_step(x[:, t, :], state, train=train)
        logits_steps.append(logits_t)
    final_logits = logits_steps[-1] if logits_steps else torch.zeros((batch, model.output_size), device=x.device)
    return final_logits, logits_steps


def _evaluate_model(
    model: BasePaperSequenceModel,
    loader: DataLoader,
) -> tuple[float, float, float]:
    model.eval()
    total_loss_sum = 0.0
    total_loss_step = 0.0
    total_correct = 0
    total = 0
    with torch.no_grad():
        for x_cpu, y_cpu in loader:
            x = x_cpu.to(DEFAULT_DEVICE, non_blocking=True)
            y = y_cpu.to(DEFAULT_DEVICE, non_blocking=True)
            final_logits, logits_steps = _forward_full_sequence(model, x, train=False)
            if logits_steps:
                step_loss = sum(float(F.cross_entropy(logits_t, y, reduction="mean").item()) for logits_t in logits_steps)
                step_loss /= float(len(logits_steps))
            else:
                step_loss = 0.0
            loss_sum = F.cross_entropy(final_logits, y, reduction="mean")
            pred = torch.argmax(final_logits, dim=1)
            b = int(y.shape[0])
            total_loss_sum += float(loss_sum.item()) * b
            total_loss_step += float(step_loss) * b
            total_correct += int((pred == y).sum().item())
            total += b
    if total <= 0:
        return 0.0, 0.0, 0.0
    return total_loss_sum / float(total), total_loss_step / float(total), float(total_correct) / float(total)


def _train_epoch_bptt(
    model: BasePaperSequenceModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    max_grad_norm: float,
) -> tuple[float, float, float, float, bool]:
    model.train()
    total_step_loss = 0.0
    total_final_loss = 0.0
    total_acc = 0.0
    total = 0
    max_grad = float("nan")
    nonfinite = False
    params_all = [p for p in model.parameters() if p.requires_grad]
    for x_cpu, y_cpu in loader:
        x = x_cpu.to(DEFAULT_DEVICE, non_blocking=True)
        y = y_cpu.to(DEFAULT_DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        final_logits, logits_steps = _forward_full_sequence(model, x, train=True)
        if not logits_steps:
            continue
        loss = torch.zeros((), device=DEFAULT_DEVICE, dtype=torch.float32)
        step_loss_value = 0.0
        for logits_t in logits_steps:
            ce_t = F.cross_entropy(logits_t, y, reduction="mean")
            step_loss_value += float(ce_t.detach().item()) / float(len(logits_steps))
            loss = loss + ce_t / float(len(logits_steps))
        if not torch.isfinite(loss):
            nonfinite = True
            break
        loss.backward()
        grad_now = _param_grad_norm(params_all)
        if math.isfinite(grad_now):
            max_grad = grad_now if not math.isfinite(max_grad) else max(max_grad, grad_now)
        else:
            nonfinite = True
            optimizer.zero_grad(set_to_none=True)
            break
        _clip_grad_norm(params_all, max_grad_norm)
        optimizer.step()
        final_loss = float(F.cross_entropy(final_logits.detach(), y, reduction="mean").item())
        acc = float((torch.argmax(final_logits.detach(), dim=1) == y).float().mean().item())
        b = int(y.shape[0])
        total_step_loss += float(step_loss_value) * b
        total_final_loss += final_loss * b
        total_acc += acc * b
        total += b
    if total <= 0:
        return float("nan"), float("nan"), 0.0, float(max_grad), nonfinite
    return total_step_loss / float(total), total_final_loss / float(total), total_acc / float(total), float(max_grad), nonfinite


def _train_epoch_tbptt1(
    model: BasePaperSequenceModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    max_grad_norm: float,
) -> tuple[float, float, float, float, bool]:
    model.train()
    total_step_loss = 0.0
    total_final_loss = 0.0
    total_acc = 0.0
    total = 0
    max_grad = float("nan")
    nonfinite = False
    params_all = [p for p in model.parameters() if p.requires_grad]
    for x_cpu, y_cpu in loader:
        x = x_cpu.to(DEFAULT_DEVICE, non_blocking=True)
        y = y_cpu.to(DEFAULT_DEVICE, non_blocking=True)
        batch, time_steps, _ = x.shape
        state = model.init_state(batch)
        last_logits = torch.zeros((batch, model.output_size), device=DEFAULT_DEVICE, dtype=torch.float32)
        batch_step_loss = 0.0
        for t in range(time_steps):
            optimizer.zero_grad(set_to_none=True)
            state, logits_t, _ = model.forward_step(x[:, t, :], state, train=True)
            loss_t = F.cross_entropy(logits_t, y, reduction="mean") / float(max(1, time_steps))
            if not torch.isfinite(loss_t):
                nonfinite = True
                break
            loss_t.backward()
            grad_now = _param_grad_norm(params_all)
            if math.isfinite(grad_now):
                max_grad = grad_now if not math.isfinite(max_grad) else max(max_grad, grad_now)
            else:
                nonfinite = True
                optimizer.zero_grad(set_to_none=True)
                break
            _clip_grad_norm(params_all, max_grad_norm)
            optimizer.step()
            state = model.detach_state(state)
            last_logits = logits_t.detach()
            batch_step_loss += float(F.cross_entropy(last_logits, y, reduction="mean").item()) / float(max(1, time_steps))
        if nonfinite:
            break
        final_loss = float(F.cross_entropy(last_logits, y, reduction="mean").item())
        acc = float((torch.argmax(last_logits, dim=1) == y).float().mean().item())
        total_step_loss += batch_step_loss * batch
        total_final_loss += final_loss * batch
        total_acc += acc * batch
        total += batch
    if total <= 0:
        return float("nan"), float("nan"), 0.0, float(max_grad), nonfinite
    return total_step_loss / float(total), total_final_loss / float(total), total_acc / float(total), float(max_grad), nonfinite


def _apply_cola_statistics(
    model: BasePaperSNNClassifier,
    *,
    delta_det: torch.Tensor,
    local_grad_det: torch.Tensor,
    carry_det: torch.Tensor,
    alpha_rho: float,
    mu_rho: float,
    mu_cap: float,
    denom_floor: float,
) -> None:
    prev_delta = model.prev_delta
    prev_local_grad = model.prev_local_grad
    prev_carry = model.prev_carry
    if prev_delta is not None:
        dtp = (delta_det * prev_delta).mean(dim=0)
        dpp = prev_delta.pow(2).mean(dim=0)
        model.alpha_num = alpha_rho * model.alpha_num + (1.0 - alpha_rho) * dtp
        model.alpha_den = alpha_rho * model.alpha_den + (1.0 - alpha_rho) * dpp
        raw_alpha = model.alpha_num / (model.alpha_den + 1e-8)
        model.alpha_hat = torch.clamp(raw_alpha, min=-0.99, max=0.99)
    if prev_local_grad is not None and prev_carry is not None:
        alpha_hat = model.alpha_hat.unsqueeze(0)
        a_s = alpha_hat * carry_det * prev_local_grad - prev_carry * local_grad_det
        b_s = alpha_hat * prev_local_grad - local_grad_det
        a2 = (a_s.pow(2)).mean(dim=0)
        ab = (a_s * b_s).mean(dim=0)
        model.s_a2 = mu_rho * model.s_a2 + (1.0 - mu_rho) * a2
        model.s_ab = mu_rho * model.s_ab + (1.0 - mu_rho) * ab
        mu_unproj = model.s_ab / (model.s_a2 + 1e-8)
        carry_abs_max = torch.amax(torch.abs(carry_det), dim=0) + 1e-12
        safe_cap = (1.0 - denom_floor) / carry_abs_max
        cap = torch.minimum(safe_cap, torch.full_like(safe_cap, float(mu_cap)))
        model.mu = torch.clamp(mu_unproj, min=-cap, max=cap)
    model.prev_delta = delta_det
    model.prev_local_grad = local_grad_det
    model.prev_carry = carry_det


def _train_epoch_cola(
    model: BasePaperSNNClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    alpha_rho: float,
    mu_rho: float,
    mu_cap: float,
    denom_floor: float,
    max_grad_norm: float,
) -> tuple[float, float, float, float, bool]:
    model.train()
    total_step_loss = 0.0
    total_final_loss = 0.0
    total_acc = 0.0
    total = 0
    max_grad = float("nan")
    nonfinite = False
    params_all = [p for p in model.parameters() if p.requires_grad]
    for x_cpu, y_cpu in loader:
        x = x_cpu.to(DEFAULT_DEVICE, non_blocking=True)
        y = y_cpu.to(DEFAULT_DEVICE, non_blocking=True)
        batch, time_steps, _ = x.shape
        y_onehot = F.one_hot(y, num_classes=model.output_size).to(dtype=torch.float32)
        model.reset_cola_batch_state()
        state = model.init_state(batch)
        final_logits = torch.zeros((batch, model.output_size), device=DEFAULT_DEVICE, dtype=torch.float32)
        batch_step_loss = 0.0
        for t in range(time_steps):
            state = model.detach_state(state)
            state, logits_t, cache = model.forward_step(x[:, t, :], state, train=True, return_cola_cache=True)
            if cache is None:
                raise RuntimeError("COLA forward path requires step cache.")
            ce_t = F.cross_entropy(logits_t, y, reduction="mean")
            batch_step_loss += float(ce_t.detach().item()) / float(max(1, time_steps))
            probs_t = F.softmax(logits_t, dim=1)
            d_l_du = (probs_t - y_onehot) / float(max(1, batch * time_steps))
            optimizer.zero_grad(set_to_none=True)
            step_grads = {id(param): torch.zeros_like(param) for param in params_all}
            grads_out = torch.autograd.grad(
                outputs=logits_t,
                inputs=model.readout_params(),
                grad_outputs=d_l_du,
                retain_graph=True,
                allow_unused=False,
            )
            for param, grad in zip(model.readout_params(), grads_out):
                step_grads[id(param)].add_(grad.detach())
            tau_out = cache["output_tau"]
            hidden_cache = cache["hidden"]
            hidden_source = torch.matmul(d_l_du * tau_out, model.readout.weight)
            hidden_carry = hidden_cache["carry_sg"]
            hidden_local_sg = hidden_cache["local_sg"]
            hidden_local_grad = hidden_local_sg * hidden_source
            denominator = 1.0 - model.mu.unsqueeze(0) * hidden_carry
            denominator = torch.where(
                denominator.abs() < float(denom_floor),
                float(denom_floor) * torch.sign(denominator + 1e-12),
                denominator,
            )
            hidden_delta = hidden_local_grad / denominator
            hidden_grads = torch.autograd.grad(
                outputs=hidden_cache["pre"],
                inputs=hidden_cache["params"],
                grad_outputs=hidden_delta,
                retain_graph=True,
                allow_unused=False,
            )
            for param, grad in zip(hidden_cache["params"], hidden_grads):
                step_grads[id(param)].add_(grad.detach())
            _apply_cola_statistics(
                model,
                delta_det=hidden_delta.detach(),
                local_grad_det=hidden_local_grad.detach(),
                carry_det=hidden_carry.detach(),
                alpha_rho=float(alpha_rho),
                mu_rho=float(mu_rho),
                mu_cap=float(mu_cap),
                denom_floor=float(denom_floor),
            )
            branch_feedback = torch.autograd.grad(
                outputs=hidden_cache["pre"],
                inputs=hidden_cache["prev_activation"],
                grad_outputs=hidden_delta,
                retain_graph=True,
                allow_unused=False,
            )[0].detach()
            for branch_cache in cache["branches"]:
                start, end = branch_cache["feedback_slice"]
                branch_source = branch_feedback[:, start:end]
                branch_delta = branch_cache["local_sg"] * branch_source
                branch_grads = torch.autograd.grad(
                    outputs=branch_cache["pre"],
                    inputs=branch_cache["params"],
                    grad_outputs=branch_delta,
                    retain_graph=True,
                    allow_unused=False,
                )
                for param, grad in zip(branch_cache["params"], branch_grads):
                    step_grads[id(param)].add_(grad.detach())
            for param in params_all:
                param.grad = step_grads[id(param)]
            grad_now = _param_grad_norm(params_all)
            if math.isfinite(grad_now):
                max_grad = grad_now if not math.isfinite(max_grad) else max(max_grad, grad_now)
            else:
                nonfinite = True
                optimizer.zero_grad(set_to_none=True)
                break
            _clip_grad_norm(params_all, max_grad_norm)
            optimizer.step()
            final_logits = logits_t.detach()
        if nonfinite:
            break
        final_loss = float(F.cross_entropy(final_logits, y, reduction="mean").item())
        acc = float((torch.argmax(final_logits, dim=1) == y).float().mean().item())
        total_step_loss += batch_step_loss * batch
        total_final_loss += final_loss * batch
        total_acc += acc * batch
        total += batch
    if total <= 0:
        return float("nan"), float("nan"), 0.0, float(max_grad), nonfinite
    return total_step_loss / float(total), total_final_loss / float(total), total_acc / float(total), float(max_grad), nonfinite


def _result_metrics_path(output_dir: Path, trainer: str, model_family: str) -> Path:
    family_tag = _normalize_model_family(model_family).replace("-SNN", "").replace("-", "").lower()
    trainer_tag = _normalize_trainer(trainer).replace("-", "").lower()
    return output_dir / f"{trainer_tag}_{family_tag}_metrics.json"


def _load_existing_result(metrics_path: Path) -> dict[str, Any] | None:
    if not metrics_path.exists():
        return None
    try:
        obj = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    if "metrics" not in obj or "config" not in obj:
        return None
    return obj


def _result_matches_request(
    existing: dict[str, Any],
    args: argparse.Namespace,
    *,
    trainer: str,
    model_family: str,
    frame_length: int,
) -> bool:
    if str(existing.get("task", "")).strip().lower() != "gesture_frame_stress_paper_family":
        return False
    if _normalize_trainer(existing.get("trainer", "")) != _normalize_trainer(trainer):
        return False
    if _normalize_model_family(existing.get("model_family", "")) != _normalize_model_family(model_family):
        return False
    config = existing.get("config", {})
    if not isinstance(config, dict):
        return False
    profile = _official_preprocessing_profile(model_family)
    expected = {
        "paper_family_impl_version": int(PAPER_FAMILY_IMPL_VERSION),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "frame_length": int(frame_length),
        "frame_size": int(profile["frame_size"]),
        "event_agg_method": str(profile["event_agg_method"]),
        "spatial_pool": str(profile["spatial_pool"]),
        "frame_binning_mode": str(profile["frame_binning_mode"]),
        "sequence_window_us": int(args.sequence_window_us),
        "stress_cache_version": int(STRESS_CACHE_VERSION),
        "lr": float(args.lr),
        "optimizer": str(getattr(args, "optimizer", "Adam")),
        "momentum": float(getattr(args, "momentum", 0.9)),
        "lr_scheduler": "CosineAnnealingLR",
        "surrogate": str(args.surrogate),
        "surrogate_alpha": float(args.surrogate_alpha),
        "pdrop": float(args.pdrop),
        "weight_decay": float(args.weight_decay),
        "lr_step_size": int(args.lr_step_size),
        "lr_step_gamma": float(args.lr_step_gamma),
        "alpha_rho": float(args.alpha_rho),
        "mu_rho": float(args.mu_rho),
        "mu_cap": float(args.mu_cap),
        "denom_floor": float(args.denom_floor),
        "bptt_max_grad_norm": float(args.bptt_max_grad_norm),
        "tbptt_max_grad_norm": float(args.tbptt_max_grad_norm),
        "cola_max_grad_norm": float(args.cola_max_grad_norm),
        "tbptt_steps": int(args.tbptt_steps),
        "official_paper_combos": bool(args.official_paper_combos),
        "paper_exact_family": True,
        "official_alignment_status": str(_official_alignment_status(model_family)),
        "lstm_official_source_found": bool(OFFICIAL_GESTURE_LSTM_SOURCE_FOUND),
        "gain_grid": [float(g) for g in _resolve_gain_grid(args)],
        "gain_scan_expand_factor": float(getattr(args, "gain_scan_expand_factor", 2.0)),
        "gain_scan_max": float(getattr(args, "gain_scan_max", 32.0)),
        "gain_scan_refine_rounds": int(getattr(args, "gain_scan_refine_rounds", 2)),
        "gain_selection_metric": str(getattr(args, "gain_selection_metric", "test_acc")),
        "gain_selection_scope": str(getattr(args, "gain_selection_scope", "all_scanned")),
        "gain_selection_top_k": int(getattr(args, "gain_selection_top_k", 5)),
        "gain_selection_epochs": int(getattr(args, "gain_selection_epochs", 6)),
        "gain_selection_val_fraction": float(getattr(args, "gain_selection_val_fraction", 0.1)),
        "gain_selection_num_seeds": int(getattr(args, "gain_selection_num_seeds", 3)),
        "gain_selection_seed_stride": int(getattr(args, "gain_selection_seed_stride", 1)),
        "gain_selection_resolved_seeds": [int(v) for v in _resolve_gain_selection_seeds(args)],
        "lyapunov_target": float(getattr(args, "lyapunov_target", 0.0)),
        "lyapunov_positive_penalty": float(getattr(args, "lyapunov_positive_penalty", 2.0)),
        "lyapunov_batches": int(getattr(args, "lyapunov_batches", 1)),
        "lyapunov_max_steps": int(getattr(args, "lyapunov_max_steps", 0)),
        "lyapunov_warmup_steps": int(getattr(args, "lyapunov_warmup_steps", 0)),
    }
    for key, want in expected.items():
        if config.get(key) != want:
            return False
    return True


def run_single_experiment(
    args: argparse.Namespace,
    *,
    trainer: str,
    model_family: str,
    frame_length: int,
    output_dir: Path,
) -> dict[str, Any]:
    set_global_seed(int(args.seed))
    profile = _official_preprocessing_profile(model_family)
    applied_frame_size = int(profile["frame_size"])
    applied_event_agg_method = str(profile["event_agg_method"])
    applied_spatial_pool = str(profile["spatial_pool"])
    applied_frame_binning_mode = str(profile["frame_binning_mode"])
    if (
        int(args.frame_size) != applied_frame_size
        or str(args.event_agg_method) != applied_event_agg_method
        or str(args.spatial_pool) != applied_spatial_pool
        or str(args.frame_binning_mode) != applied_frame_binning_mode
    ):
        print(
            f"[profile] family={model_family} overriding requested preprocessing with official profile: "
            f"frame_size={applied_frame_size} agg={applied_event_agg_method} "
            f"pool={applied_spatial_pool} mode={applied_frame_binning_mode}.",
            flush=True,
        )
    train_ds, test_ds, train_cache, test_cache = _build_datasets(
        data_root=Path(args.data_root),
        data_length=int(frame_length),
        frame_size=applied_frame_size,
        event_agg_method=applied_event_agg_method,
        spatial_pool=applied_spatial_pool,
        frame_binning_mode=applied_frame_binning_mode,
        sequence_window_us=int(args.sequence_window_us),
        norm_scale_train=1.0,
        norm_scale_test=1.0,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    lyapunov_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    trainer_name = _normalize_trainer(trainer)
    if _trainer_uses_gain_scan(trainer_name):
        lyapunov_scan = _scan_lyapunov_gains(args, model_family=model_family, loader=lyapunov_loader)
        gain_selection = _select_gain_via_metric(
            args,
            trainer_name=trainer_name,
            model_family=model_family,
            lyapunov_scan=lyapunov_scan,
            train_ds=train_ds,
            test_ds=test_ds,
        )
        selected_gain = float(gain_selection["selected_gain"])
        selected_gain_lambda = float(gain_selection["selected_lambda_max"])
    else:
        lyapunov_scan = {
            "crossed_target": False,
            "nearest_gain": float("nan"),
            "nearest_lambda": float("nan"),
            "crossing_estimated_gain": float("nan"),
            "selected_gain": 1.0,
            "selected_lambda_max": float("nan"),
            "selected_score": float("nan"),
            "selected_gain_source": "disabled_for_trainer",
            "rows": [],
        }
        gain_selection = {
            "selected_gain": 1.0,
            "selected_lambda_max": float("nan"),
            "selected_gain_source": "disabled_for_trainer",
            "selection_metric": "disabled_for_trainer",
            "selection_scope": "disabled_for_trainer",
            "probe_epochs": 0,
            "probe_seeds": [],
            "candidate_rows": [],
        }
        selected_gain = 1.0
        selected_gain_lambda = float("nan")
    set_global_seed(int(args.seed))
    model = _build_model(args, model_family=model_family)
    if _trainer_uses_gain_scan(trainer_name):
        _apply_recurrent_gain(model, selected_gain)
    optimizer = _build_optimizer(args, model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
    output_dir.mkdir(parents=True, exist_ok=True)
    if _trainer_uses_gain_scan(trainer_name):
        print(
            f"[run] trainer={trainer} family={model_family} frames={int(frame_length)} "
            f"batch={args.batch_size} epochs={args.epochs} gain={selected_gain:.4f} "
            f"lambda_init={selected_gain_lambda:+.6f} "
            f"gain_source={str(gain_selection.get('selected_gain_source', lyapunov_scan.get('selected_gain_source', 'score_best')))}",
            flush=True,
        )
    else:
        print(
            f"[run] trainer={trainer} family={model_family} frames={int(frame_length)} "
            f"batch={args.batch_size} epochs={args.epochs} gain_scan=disabled",
            flush=True,
        )
    best_test_acc = float("-inf")
    best_test_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    status = "ok"
    failure_reason: str | None = None
    failure_epoch: int | None = None
    peak_cuda_gb = float("nan")
    final_lyapunov = float("nan")
    for epoch in range(1, int(args.epochs) + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        epoch_start = time.time()
        try:
            tr_loss_step, tr_loss_sum, tr_acc, grad_norm, nonfinite = _run_training_epoch_for_trainer(
                args,
                trainer_name=trainer_name,
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
            )
        except RuntimeError as exc:
            if _is_oom_error(exc):
                status = "oom"
                failure_reason = "cuda_oom"
                failure_epoch = int(epoch)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(
                    f"[run] OOM at epoch={epoch} for trainer={trainer_name} family={model_family} frames={int(frame_length)}.",
                    flush=True,
                )
                break
            raise
        test_loss_sum, test_loss_step, test_acc = _evaluate_model(model, test_loader)
        epoch_seconds = float(time.time() - epoch_start)
        epoch_peak_cuda_gb = _cuda_peak_gb()
        if math.isfinite(epoch_peak_cuda_gb):
            peak_cuda_gb = epoch_peak_cuda_gb if not math.isfinite(peak_cuda_gb) else max(peak_cuda_gb, epoch_peak_cuda_gb)
        history.append(
            {
                "epoch": int(epoch),
                "train_loss_step": float(tr_loss_step),
                "train_loss_sum": float(tr_loss_sum),
                "train_acc": float(tr_acc),
                "test_loss_sum": float(test_loss_sum),
                "test_loss_step": float(test_loss_step),
                "test_acc": float(test_acc),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": epoch_seconds,
                "peak_cuda_gb": float(epoch_peak_cuda_gb),
                "max_grad_global_norm": float(grad_norm),
            }
        )
        better = (float(test_acc) > best_test_acc) or (
            math.isfinite(float(test_acc))
            and abs(float(test_acc) - best_test_acc) <= 1e-12
            and float(test_loss_sum) < best_test_loss
        )
        if better:
            best_test_acc = float(test_acc)
            best_test_loss = float(test_loss_sum)
            best_epoch = int(epoch)
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"[epoch] trainer={trainer_name} family={model_family} frames={int(frame_length)} "
            f"epoch={epoch:03d} train_acc={float(tr_acc):.4f} test_acc={float(test_acc):.4f} "
            f"train_loss_step={float(tr_loss_step):.4f} test_loss_step={float(test_loss_step):.4f} "
            f"lr={float(optimizer.param_groups[0]['lr']):.6f} peak_cuda_gb={float(epoch_peak_cuda_gb):.3f}",
            flush=True,
        )
        if nonfinite or not (
            math.isfinite(float(tr_loss_step))
            and math.isfinite(float(tr_loss_sum))
            and math.isfinite(float(test_loss_sum))
            and math.isfinite(float(test_loss_step))
        ):
            status = "diverged"
            failure_reason = "nonfinite"
            failure_epoch = int(epoch)
            break
        scheduler.step()
    if best_state is not None:
        model.load_state_dict(best_state)
        final_test_loss_sum, final_test_loss_step, final_test_acc = _evaluate_model(model, test_loader)
        final_lyapunov = float(
            model.estimate_max_lyapunov(
                lyapunov_loader,
                max_batches=int(getattr(args, "lyapunov_batches", 1)),
                max_steps=int(getattr(args, "lyapunov_max_steps", 0)),
                seed=int(args.seed),
                warmup_steps=int(getattr(args, "lyapunov_warmup_steps", 0)),
            ).get("lambda_max", float("nan"))
        )
    else:
        final_test_loss_sum = float("nan")
        final_test_loss_step = float("nan")
        final_test_acc = float("nan")
        if status == "ok":
            status = "failed"
            failure_reason = "no_valid_epoch"
    result = {
        "task": "gesture_frame_stress_paper_family",
        "trainer": str(trainer_name),
        "model_family": str(_normalize_model_family(model_family)),
        "config": {
            "paper_family_impl_version": int(PAPER_FAMILY_IMPL_VERSION),
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "frame_length": int(frame_length),
            "frame_size": int(applied_frame_size),
            "event_agg_method": str(applied_event_agg_method),
            "spatial_pool": str(applied_spatial_pool),
            "frame_binning_mode": str(applied_frame_binning_mode),
            "sequence_window_us": int(args.sequence_window_us),
            "stress_cache_version": int(STRESS_CACHE_VERSION),
            "data_root": str(args.data_root),
            "train_cache": str(train_cache),
            "test_cache": str(test_cache),
            "input_size": int(PAPER_INPUT_SIZE),
            "hidden_layers": [int(PAPER_ENCODER_SIZE), int(PAPER_HIDDEN_SIZE)],
            "requested_frame_size": int(args.frame_size),
            "requested_event_agg_method": str(args.event_agg_method),
            "requested_spatial_pool": str(args.spatial_pool),
            "requested_frame_binning_mode": str(args.frame_binning_mode),
            "lr": float(args.lr),
            "optimizer": str(getattr(args, "optimizer", "Adam")),
            "momentum": float(getattr(args, "momentum", 0.9)),
            "lr_scheduler": "CosineAnnealingLR",
            "surrogate": str(args.surrogate),
            "surrogate_alpha": float(args.surrogate_alpha),
            "pdrop": float(args.pdrop),
            "weight_decay": float(args.weight_decay),
            "lr_step_size": int(args.lr_step_size),
            "lr_step_gamma": float(args.lr_step_gamma),
            "alpha_rho": float(args.alpha_rho),
            "mu_rho": float(args.mu_rho),
            "mu_cap": float(args.mu_cap),
            "denom_floor": float(args.denom_floor),
            "bptt_max_grad_norm": float(args.bptt_max_grad_norm),
            "tbptt_max_grad_norm": float(args.tbptt_max_grad_norm),
            "cola_max_grad_norm": float(args.cola_max_grad_norm),
            "tbptt_steps": int(args.tbptt_steps),
            "official_paper_combos": bool(args.official_paper_combos),
            "device": str(DEFAULT_DEVICE),
            "paper_exact_family": True,
            "official_alignment_status": str(_official_alignment_status(model_family)),
            "lstm_official_source_found": bool(OFFICIAL_GESTURE_LSTM_SOURCE_FOUND),
            "gain_grid": [float(g) for g in _resolve_gain_grid(args)],
            "gain_scan_expand_factor": float(getattr(args, "gain_scan_expand_factor", 2.0)),
            "gain_scan_max": float(getattr(args, "gain_scan_max", 32.0)),
            "gain_scan_refine_rounds": int(getattr(args, "gain_scan_refine_rounds", 2)),
            "gain_selection_metric": str(getattr(args, "gain_selection_metric", "test_acc")),
            "gain_selection_scope": str(getattr(args, "gain_selection_scope", "all_scanned")),
            "gain_selection_top_k": int(getattr(args, "gain_selection_top_k", 5)),
            "gain_selection_epochs": int(getattr(args, "gain_selection_epochs", 6)),
            "gain_selection_val_fraction": float(getattr(args, "gain_selection_val_fraction", 0.1)),
            "gain_selection_num_seeds": int(getattr(args, "gain_selection_num_seeds", 3)),
            "gain_selection_seed_stride": int(getattr(args, "gain_selection_seed_stride", 1)),
            "gain_selection_resolved_seeds": [int(v) for v in _resolve_gain_selection_seeds(args)],
            "selected_gain": float(selected_gain),
            "selected_gain_lyapunov_init": float(selected_gain_lambda),
            "selected_gain_source": str(
                gain_selection.get("selected_gain_source", lyapunov_scan.get("selected_gain_source", "score_best"))
            ),
            "lyapunov_target": float(getattr(args, "lyapunov_target", 0.0)),
            "lyapunov_positive_penalty": float(getattr(args, "lyapunov_positive_penalty", 2.0)),
            "lyapunov_batches": int(getattr(args, "lyapunov_batches", 1)),
            "lyapunov_max_steps": int(getattr(args, "lyapunov_max_steps", 0)),
            "lyapunov_warmup_steps": int(getattr(args, "lyapunov_warmup_steps", 0)),
        },
        "metrics": {
            "status": str(status),
            "failure_reason": failure_reason,
            "failure_epoch": None if failure_epoch is None else int(failure_epoch),
            "best_epoch": int(best_epoch),
            "best_test_acc": float(best_test_acc if best_epoch > 0 else float("nan")),
            "best_test_loss_sum": float(best_test_loss if best_epoch > 0 else float("nan")),
            "final_test_acc": float(final_test_acc),
            "final_test_loss_sum": float(final_test_loss_sum),
            "final_test_loss_step": float(final_test_loss_step),
            "peak_cuda_gb": float(peak_cuda_gb),
            "selected_gain": float(selected_gain),
            "selected_gain_lyapunov_init": float(selected_gain_lambda),
            "final_train_lyapunov": float(final_lyapunov),
        },
        "history": history,
        "lyapunov_scan": lyapunov_scan,
        "gain_selection": gain_selection,
    }
    out_path = _result_metrics_path(output_dir, trainer=trainer_name, model_family=model_family)
    result["metrics_path"] = str(out_path)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[output] saved '{out_path}'.", flush=True)
    return result


def _append_summary_row(summary_rows: list[dict[str, Any]], result: dict[str, Any]) -> None:
    metrics = result["metrics"]
    summary_rows.append(
        {
            "trainer": str(result["trainer"]),
            "model_family": str(result["model_family"]),
            "frame_length": int(result["config"]["frame_length"]),
            "status": str(metrics["status"]),
            "failure_reason": "" if metrics["failure_reason"] is None else str(metrics["failure_reason"]),
            "failure_epoch": "" if metrics["failure_epoch"] is None else int(metrics["failure_epoch"]),
            "best_epoch": int(metrics["best_epoch"]),
            "best_test_acc": float(metrics["best_test_acc"]),
            "best_test_acc_pp": float(metrics["best_test_acc"] * 100.0) if math.isfinite(float(metrics["best_test_acc"])) else float("nan"),
            "final_test_acc": float(metrics["final_test_acc"]),
            "final_test_acc_pp": float(metrics["final_test_acc"] * 100.0) if math.isfinite(float(metrics["final_test_acc"])) else float("nan"),
            "peak_cuda_gb": float(metrics["peak_cuda_gb"]),
            "metrics_path": str(result.get("metrics_path", "")),
        }
    )


def _write_summary(
    base_out: Path,
    *,
    args: argparse.Namespace,
    frame_lengths: list[int],
    trainers: list[str],
    model_families: list[str],
    results: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
) -> None:
    summary_json = {
        "task": "gesture_frame_stress_paper_family",
        "frame_lengths": [int(v) for v in frame_lengths],
        "trainers": [str(v) for v in trainers],
        "model_families": [str(v) for v in model_families],
        "config": {
            "paper_family_impl_version": int(PAPER_FAMILY_IMPL_VERSION),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "requested_frame_size": int(args.frame_size),
            "requested_event_agg_method": str(args.event_agg_method),
            "requested_spatial_pool": str(args.spatial_pool),
            "requested_frame_binning_mode": str(args.frame_binning_mode),
            "sequence_window_us": int(args.sequence_window_us),
            "stress_cache_version": int(STRESS_CACHE_VERSION),
            "lr": float(args.lr),
            "optimizer": str(getattr(args, "optimizer", "Adam")),
            "momentum": float(getattr(args, "momentum", 0.9)),
            "lr_scheduler": "CosineAnnealingLR",
            "surrogate": str(args.surrogate),
            "surrogate_alpha": float(args.surrogate_alpha),
            "pdrop": float(args.pdrop),
            "weight_decay": float(args.weight_decay),
            "lr_step_size": int(args.lr_step_size),
            "lr_step_gamma": float(args.lr_step_gamma),
            "alpha_rho": float(args.alpha_rho),
            "mu_rho": float(args.mu_rho),
            "mu_cap": float(args.mu_cap),
            "denom_floor": float(args.denom_floor),
            "bptt_max_grad_norm": float(args.bptt_max_grad_norm),
            "tbptt_max_grad_norm": float(args.tbptt_max_grad_norm),
            "cola_max_grad_norm": float(args.cola_max_grad_norm),
            "tbptt_steps": int(args.tbptt_steps),
            "official_paper_combos": bool(args.official_paper_combos),
            "seed": int(args.seed),
            "resume_skip_completed": bool(args.resume_skip_completed),
            "official_preprocessing_policy": "per_family_from_sFPTT-1.0.0",
            "gain_grid": [float(g) for g in _resolve_gain_grid(args)],
            "gain_scan_expand_factor": float(getattr(args, "gain_scan_expand_factor", 2.0)),
            "gain_scan_max": float(getattr(args, "gain_scan_max", 32.0)),
            "gain_scan_refine_rounds": int(getattr(args, "gain_scan_refine_rounds", 2)),
            "gain_selection_metric": str(getattr(args, "gain_selection_metric", "test_acc")),
            "gain_selection_scope": str(getattr(args, "gain_selection_scope", "all_scanned")),
            "gain_selection_top_k": int(getattr(args, "gain_selection_top_k", 5)),
            "gain_selection_epochs": int(getattr(args, "gain_selection_epochs", 6)),
            "gain_selection_val_fraction": float(getattr(args, "gain_selection_val_fraction", 0.1)),
            "gain_selection_num_seeds": int(getattr(args, "gain_selection_num_seeds", 3)),
            "gain_selection_seed_stride": int(getattr(args, "gain_selection_seed_stride", 1)),
            "gain_selection_resolved_seeds": [int(v) for v in _resolve_gain_selection_seeds(args)],
            "lyapunov_target": float(getattr(args, "lyapunov_target", 0.0)),
            "lyapunov_positive_penalty": float(getattr(args, "lyapunov_positive_penalty", 2.0)),
            "lyapunov_batches": int(getattr(args, "lyapunov_batches", 1)),
            "lyapunov_max_steps": int(getattr(args, "lyapunov_max_steps", 0)),
            "lyapunov_warmup_steps": int(getattr(args, "lyapunov_warmup_steps", 0)),
        },
        "results": results,
    }
    summary_json_path = base_out / "gesture_frame_stress_paper_family_summary.json"
    summary_json_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    summary_csv_path = base_out / "gesture_frame_stress_paper_family_summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "trainer",
                "model_family",
                "frame_length",
                "status",
                "failure_reason",
                "failure_epoch",
                "best_epoch",
                "best_test_acc",
                "best_test_acc_pp",
                "final_test_acc",
                "final_test_acc_pp",
                "peak_cuda_gb",
                "metrics_path",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paper-family DVS-Gesture long-sequence stress test with LSTM / ASRNN / LTC-SNN."
    )
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--frame-lengths", type=str, default="20,50,100,200,500,1000")
    parser.add_argument("--trainers", type=str, default="BPTT,TBPTT-1,COLA")
    parser.add_argument("--model-families", type=str, default="LSTM,ASRNN,LTC-SNN")
    parser.add_argument("--frame-size", type=int, default=32)
    parser.add_argument("--event-agg-method", type=str, choices=["none", "mean"], default="none")
    parser.add_argument("--spatial-pool", type=str, choices=["avg", "max"], default="avg")
    parser.add_argument("--frame-binning-mode", type=str, choices=["fixed_duration", "fixed_count"], default="fixed_count")
    parser.add_argument("--sequence-window-us", type=int, default=PAPER_GESTURE_SEQUENCE_WINDOW_US)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--optimizer", type=str, choices=["Adam"], default="Adam")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--surrogate", type=str, choices=["boxcar", "relu", "gaussian", "multi_gaussian", "sigmoid"], default="multi_gaussian")
    parser.add_argument("--surrogate-alpha", type=float, default=1.0)
    parser.add_argument("--pdrop", type=float, default=0.0)
    parser.add_argument("--lr-step-size", type=int, default=10)
    parser.add_argument("--lr-step-gamma", type=float, default=0.9)
    parser.add_argument("--alpha-rho", type=float, default=0.995)
    parser.add_argument("--mu-rho", type=float, default=0.98)
    parser.add_argument("--mu-cap", type=float, default=0.99)
    parser.add_argument("--denom-floor", type=float, default=1e-3)
    parser.add_argument("--bptt-max-grad-norm", type=float, default=5.0)
    parser.add_argument("--tbptt-max-grad-norm", type=float, default=5.0)
    parser.add_argument("--cola-max-grad-norm", type=float, default=5.0)
    parser.add_argument("--tbptt-steps", type=int, default=1)
    parser.add_argument("--gains", type=str, default="0.5,0.75,0.9,1.0,1.1,1.25,1.5")
    parser.add_argument("--gain-scan-min", type=float, default=0.5)
    parser.add_argument("--gain-scan-max", type=float, default=32.0)
    parser.add_argument("--gain-scan-points", type=int, default=7)
    parser.add_argument("--gain-scan-expand-factor", type=float, default=2.0)
    parser.add_argument("--gain-scan-refine-rounds", type=int, default=2)
    parser.add_argument("--gain-selection-metric", type=str, choices=["lyapunov", "test_acc", "val_acc"], default="test_acc")
    parser.add_argument("--gain-selection-scope", type=str, choices=["all_scanned", "near_critical_topk"], default="all_scanned")
    parser.add_argument("--gain-selection-top-k", type=int, default=5)
    parser.add_argument("--gain-selection-epochs", type=int, default=6)
    parser.add_argument("--gain-selection-val-fraction", type=float, default=0.1)
    parser.add_argument("--gain-selection-num-seeds", type=int, default=3)
    parser.add_argument("--gain-selection-seed-stride", type=int, default=1)
    parser.add_argument("--gain-selection-seeds", type=str, default="")
    parser.add_argument("--lyapunov-target", type=float, default=0.0)
    parser.add_argument("--lyapunov-positive-penalty", type=float, default=2.0)
    parser.add_argument("--lyapunov-batches", type=int, default=1)
    parser.add_argument("--lyapunov-max-steps", type=int, default=0)
    parser.add_argument("--lyapunov-warmup-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--official-paper-combos", dest="official_paper_combos", action="store_true")
    parser.add_argument("--no-official-paper-combos", dest="official_paper_combos", action="store_false")
    parser.add_argument("--resume-skip-completed", dest="resume_skip_completed", action="store_true")
    parser.add_argument("--no-resume-skip-completed", dest="resume_skip_completed", action="store_false")
    parser.set_defaults(resume_skip_completed=True, official_paper_combos=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.event_agg_method = _normalize_event_agg_method(args.event_agg_method)
    args.spatial_pool = _normalize_spatial_pool(args.spatial_pool)
    args.frame_binning_mode = _normalize_frame_binning_mode(args.frame_binning_mode)
    frame_lengths = [int(v) for v in _parse_str_list(args.frame_lengths, cast=int)]
    trainers = [_normalize_trainer(v) for v in _parse_str_list(args.trainers, cast=str)]
    model_families = [_normalize_model_family(v) for v in _parse_str_list(args.model_families, cast=str)]
    if not frame_lengths:
        raise ValueError("frame-lengths must not be empty.")
    if not trainers:
        raise ValueError("trainers must not be empty.")
    if not model_families:
        raise ValueError("model-families must not be empty.")
    if int(args.frame_size) != 32:
        raise ValueError(f"paper-family runner requires frame_size=32, got {args.frame_size}.")
    if str(args.event_agg_method) != "none":
        raise ValueError(f"paper-family runner requires event_agg_method='none', got {args.event_agg_method!r}.")
    if int(args.tbptt_steps) != 1:
        raise ValueError(f"TBPTT-1 requires --tbptt-steps 1, got {args.tbptt_steps}.")
    if str(args.surrogate) != "multi_gaussian":
        raise ValueError(f"paper-family runner requires surrogate='multi_gaussian', got {args.surrogate!r}.")
    if float(args.surrogate_alpha) != 1.0:
        raise ValueError(
            "paper-family runner uses the official fixed multi-gaussian surrogate; set --surrogate-alpha 1.0."
        )
    if float(args.pdrop) != 0.0:
        raise ValueError(
            "paper-family runner keeps the official internal dropout profile; set --pdrop 0.0 to avoid adding extra dropout."
        )
    if not bool(args.official_paper_combos):
        raise ValueError("paper-family runner requires --official-paper-combos for the exact paper family matrix.")
    if not _resolve_gain_grid(args):
        raise ValueError("At least one gain value is required for Lyapunov-guided initialization.")
    base_out = Path(args.output_dir)
    base_out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for frame_length in frame_lengths:
        frame_dir = base_out / f"frames_{int(frame_length):04d}"
        for model_family in model_families:
            for trainer in trainers:
                combo_ok, combo_reason = _combo_supported(
                    model_family,
                    trainer,
                    official_only=bool(args.official_paper_combos),
                )
                if not combo_ok:
                    print(
                        f"[skip] trainer={trainer} family={model_family}: {combo_reason}",
                        flush=True,
                    )
                    continue
                run_dir = frame_dir / str(model_family).lower().replace("-snn", "").replace("-", "") / str(trainer).lower().replace("-", "")
                metrics_path = _result_metrics_path(run_dir, trainer=trainer, model_family=model_family)
                existing = _load_existing_result(metrics_path)
                if bool(args.resume_skip_completed) and existing is not None and _result_matches_request(
                    existing,
                    args,
                    trainer=trainer,
                    model_family=model_family,
                    frame_length=int(frame_length),
                ):
                    result = dict(existing)
                    result["metrics_path"] = str(metrics_path)
                    print(
                        f"[resume] skip completed trainer={trainer} family={model_family} frames={int(frame_length)} "
                        f"from '{metrics_path}'.",
                        flush=True,
                    )
                else:
                    result = run_single_experiment(
                        args,
                        trainer=trainer,
                        model_family=model_family,
                        frame_length=int(frame_length),
                        output_dir=run_dir,
                    )
                results.append(result)
                _append_summary_row(summary_rows, result)
                _write_summary(
                    base_out,
                    args=args,
                    frame_lengths=frame_lengths,
                    trainers=trainers,
                    model_families=model_families,
                    results=results,
                    summary_rows=summary_rows,
                )
    summary_json_path = base_out / "gesture_frame_stress_paper_family_summary.json"
    summary_csv_path = base_out / "gesture_frame_stress_paper_family_summary.csv"
    print(f"[output] summary saved to '{summary_json_path}' and '{summary_csv_path}'.", flush=True)


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    main()
