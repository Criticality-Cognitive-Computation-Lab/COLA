"""Shared dataset, model, and training helpers for SNN experiments."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cola.models.snn import build_snn_cola_rule

DATA_ROOT = PROJECT_ROOT / "data"
MNIST_NPZ = "mnist.npz"
FASHION_MNIST_NPZ = "fashion-mnist.npz"
FASHION_MNIST_NPZ_ALT = "fashion_mnist.npz"
TIMIT_DEFAULT_DIR = DATA_ROOT / "timit_processed"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_float_images(images: np.ndarray) -> np.ndarray:
    images = images.astype(np.float32)
    if images.max() > 1.0:
        images = images / 255.0
    return images


def _load_npz_dataset(candidate_paths: Iterable[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    for path in candidate_paths:
        if path.exists():
            with np.load(path) as npz_data:
                x_train = npz_data["x_train"]
                y_train = npz_data["y_train"]
                x_test = npz_data["x_test"]
                y_test = npz_data["y_test"]
            print(f"Loaded dataset from '{path}'.")
            return x_train, y_train, x_test, y_test
    return None


def load_mnist_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
    npz_path: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidate_paths = []
    if npz_path is not None:
        candidate_paths.append(Path(npz_path))
    candidate_paths.extend(
        [
            DATA_ROOT / MNIST_NPZ,
            Path(MNIST_NPZ),
            Path.home() / ".keras" / "datasets" / MNIST_NPZ,
        ]
    )
    cached = _load_npz_dataset(candidate_paths)
    if cached is None:
        try:
            from torchvision.datasets import MNIST  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "MNIST dataset was not found locally and torchvision is unavailable."
            ) from exc
        train_set = MNIST(root=str(DATA_ROOT), train=True, download=True)
        test_set = MNIST(root=str(DATA_ROOT), train=False, download=True)
        x_train = train_set.data.numpy()
        y_train = train_set.targets.numpy()
        x_test = test_set.data.numpy()
        y_test = test_set.targets.numpy()
        print("Loaded MNIST data via torchvision.datasets.MNIST.")
    else:
        x_train, y_train, x_test, y_test = cached

    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]

    x_train = _to_float_images(x_train)[:, None, :, :]
    x_test = _to_float_images(x_test)[:, None, :, :]
    return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64)


def load_fashion_mnist_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
    npz_path: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidate_paths = []
    if npz_path is not None:
        candidate_paths.append(Path(npz_path))
    candidate_paths.extend(
        [
            DATA_ROOT / FASHION_MNIST_NPZ,
            DATA_ROOT / FASHION_MNIST_NPZ_ALT,
            Path(FASHION_MNIST_NPZ),
            Path(FASHION_MNIST_NPZ_ALT),
            Path.home() / ".keras" / "datasets" / FASHION_MNIST_NPZ,
            Path.home() / ".keras" / "datasets" / FASHION_MNIST_NPZ_ALT,
        ]
    )
    cached = _load_npz_dataset(candidate_paths)
    if cached is None:
        try:
            from torchvision.datasets import FashionMNIST  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "Fashion-MNIST dataset was not found locally and torchvision is unavailable."
            ) from exc
        train_set = FashionMNIST(root=str(DATA_ROOT), train=True, download=True)
        test_set = FashionMNIST(root=str(DATA_ROOT), train=False, download=True)
        x_train = train_set.data.numpy()
        y_train = train_set.targets.numpy()
        x_test = test_set.data.numpy()
        y_test = test_set.targets.numpy()
        print("Loaded Fashion-MNIST data via torchvision.datasets.FashionMNIST.")
    else:
        x_train, y_train, x_test, y_test = cached

    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]

    x_train = _to_float_images(x_train)[:, None, :, :]
    x_test = _to_float_images(x_test)[:, None, :, :]
    return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64)


def load_permuted_mnist_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
    permute_seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_images, train_labels, test_images, test_labels = load_mnist_images(
        train_limit=train_limit,
        test_limit=test_limit,
    )
    rng = np.random.default_rng(permute_seed)
    perm = rng.permutation(28 * 28)
    train_flat = train_images.reshape(train_images.shape[0], -1)[:, perm]
    test_flat = test_images.reshape(test_images.shape[0], -1)[:, perm]
    train_images = train_flat.reshape(-1, 1, 28, 28)
    test_images = test_flat.reshape(-1, 1, 28, 28)
    return train_images, train_labels, test_images, test_labels


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _ensure_feature_dim(features: np.ndarray, target_dim: int) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got shape={x.shape}.")
    current_dim = int(x.shape[1])
    if current_dim == target_dim:
        return x
    if current_dim > target_dim:
        return x[:, :target_dim]
    pad = np.zeros((x.shape[0], target_dim - current_dim), dtype=x.dtype)
    return np.concatenate([x, pad], axis=1)


def _load_timit_split(
    split_dir: Path,
    feature_file: str,
    target_dim: int,
    utterance_limit: int | None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    feature_path = split_dir / feature_file
    label_path = split_dir / "reduced_phonems.pickle"
    if not feature_path.exists():
        raise FileNotFoundError(f"Missing TIMIT feature file: {feature_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Missing TIMIT label file: {label_path}")

    raw_features = _load_pickle(feature_path)
    raw_labels = _load_pickle(label_path)
    if len(raw_features) != len(raw_labels):
        if len(raw_features) == 0 and len(raw_labels) > 0 and feature_file == "htk.pickle":
            raise ValueError(
                f"TIMIT split '{split_dir.name}' has 0 HTK features but {len(raw_labels)} labels. "
                "This dataset was processed without HTK files. "
                "Use '--feature-type mfcc' (or 'fbank'), or regenerate processed data with HTK features."
            )
        raise ValueError(
            f"TIMIT split '{split_dir.name}' has mismatched feature/label counts: "
            f"{len(raw_features)} vs {len(raw_labels)}."
        )

    if utterance_limit is not None and utterance_limit > 0:
        raw_features = raw_features[:utterance_limit]
        raw_labels = raw_labels[:utterance_limit]

    feats: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for idx, (f, y) in enumerate(zip(raw_features, raw_labels)):
        f_np = _ensure_feature_dim(np.asarray(f, dtype=np.float32), target_dim=target_dim)
        y_np = np.asarray(y, dtype=np.int64).reshape(-1)
        if f_np.shape[0] != y_np.shape[0]:
            raise ValueError(
                f"TIMIT split '{split_dir.name}', utterance #{idx} has length mismatch: "
                f"features={f_np.shape[0]}, labels={y_np.shape[0]}."
            )
        feats.append(f_np)
        labels.append(y_np)
    return feats, labels


def load_timit_processed(
    dataset_dir: str | None = None,
    feature_type: str = "mfcc",
    input_dim: int = 39,
    train_limit: int | None = None,
    dev_limit: int | None = None,
    test_limit: int | None = None,
) -> Dict[str, Any]:
    split_root = Path(dataset_dir) if dataset_dir else TIMIT_DEFAULT_DIR
    feature_file_map = {
        "mfcc": "mfccs.pickle",
        "fbank": "filter_banks.pickle",
        "htk": "htk.pickle",
    }
    key = str(feature_type).lower()
    if key not in feature_file_map:
        raise ValueError(f"Unsupported TIMIT feature_type={feature_type!r}.")
    feature_file = feature_file_map[key]

    train_dir = split_root / "train"
    dev_dir = split_root / "develop"
    test_dir = split_root / "test"
    for p in [train_dir, dev_dir, test_dir]:
        if not p.exists():
            raise FileNotFoundError(
                f"TIMIT processed split directory not found: {p}. "
                "Please run timit_processing.py first."
            )

    train_features, train_labels = _load_timit_split(
        train_dir, feature_file=feature_file, target_dim=input_dim, utterance_limit=train_limit
    )
    dev_features, dev_labels = _load_timit_split(
        dev_dir, feature_file=feature_file, target_dim=input_dim, utterance_limit=dev_limit
    )
    test_features, test_labels = _load_timit_split(
        test_dir, feature_file=feature_file, target_dim=input_dim, utterance_limit=test_limit
    )

    return {
        "train_features": train_features,
        "train_labels": train_labels,
        "dev_features": dev_features,
        "dev_labels": dev_labels,
        "test_features": test_features,
        "test_labels": test_labels,
        "input_size": int(input_dim),
        "output_size": 39,
    }


def split_train_val(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    val_ratio: float,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    total = int(inputs.shape[0])
    indices = rng.permutation(total)
    val_count = max(1, int(total * val_ratio))
    val_idx = torch.as_tensor(indices[:val_count], dtype=torch.long)
    train_idx = torch.as_tensor(indices[val_count:], dtype=torch.long)
    return inputs[train_idx], labels[train_idx], inputs[val_idx], labels[val_idx]


def build_time_weights(time_steps: int, mode: str | None) -> np.ndarray | None:
    mode = "none" if mode is None else str(mode).lower()
    if mode == "none":
        return None
    if mode == "final":
        w = np.zeros((time_steps,), dtype=np.float32)
        w[-1] = 1.0
        return w
    if mode == "late":
        w = np.zeros((time_steps,), dtype=np.float32)
        start = max(0, int(math.floor(time_steps * 0.7)))
        w[start:] = 1.0
        if float(w.sum()) <= 0.0:
            w[-1] = 1.0
        return w
    raise ValueError(f"Unsupported time_weighting={mode}")


def parse_hidden_layers(spec: Any, fallback: int | None = None) -> list[int]:
    if isinstance(spec, (list, tuple)):
        vals = [int(v) for v in spec]
        vals = [v for v in vals if v > 0]
        if vals:
            return vals
    if isinstance(spec, (int, np.integer)):
        v = int(spec)
        if v > 0:
            return [v]
    text = str(spec).strip() if spec is not None else ""
    if text:
        vals = [int(x.strip()) for x in text.split(",") if x.strip()]
        vals = [v for v in vals if v > 0]
        if vals:
            return vals
    if fallback is not None and int(fallback) > 0:
        return [int(fallback)]
    raise ValueError(f"Invalid hidden-layer specification: {spec!r}")


def _build_loader(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = TensorDataset(inputs, labels)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _sequence_collate(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
    max_steps: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(batch)
    if batch_size <= 0:
        raise ValueError("Received empty batch in sequence collate.")
    feature_dim = int(batch[0][0].shape[1])
    lengths = [int(item[0].shape[0]) for item in batch]
    if max_steps > 0:
        lengths = [min(l, max_steps) for l in lengths]
    max_len = max(lengths)

    features = torch.zeros(batch_size, max_len, feature_dim, dtype=torch.float32)
    labels = torch.zeros(batch_size, max_len, dtype=torch.long)
    mask = torch.zeros(batch_size, max_len, dtype=torch.float32)
    for i, (f_seq, y_seq) in enumerate(batch):
        cur_len = lengths[i]
        if cur_len <= 0:
            continue
        features[i, :cur_len] = f_seq[:cur_len]
        labels[i, :cur_len] = y_seq[:cur_len]
        mask[i, :cur_len] = 1.0
    return features, labels, mask


def _build_sequence_loader(
    features: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    batch_size: int,
    shuffle: bool,
    max_steps: int = 0,
) -> DataLoader:
    tensors = [
        (
            torch.as_tensor(np.asarray(x, dtype=np.float32)),
            torch.as_tensor(np.asarray(y, dtype=np.int64)),
        )
        for x, y in zip(features, labels)
    ]
    return DataLoader(
        tensors,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        collate_fn=lambda b: _sequence_collate(b, max_steps=max_steps),
    )


def _aggregate_logits(logits_seq: torch.Tensor, step_weights: torch.Tensor | None) -> torch.Tensor:
    if step_weights is None:
        return logits_seq.mean(dim=1)
    w = step_weights.view(1, -1, 1)
    denom = step_weights.sum().clamp_min(1e-8)
    return (logits_seq * w).sum(dim=1) / denom


def _sequence_ce_loss(
    logits_seq: torch.Tensor,
    labels: torch.Tensor,
    step_weights: torch.Tensor | None,
) -> torch.Tensor:
    batch_size, time_steps, n_classes = logits_seq.shape
    labels_expanded = labels.view(-1, 1).expand(-1, time_steps).reshape(-1)
    ce = F.cross_entropy(logits_seq.reshape(batch_size * time_steps, n_classes), labels_expanded, reduction="none")
    ce = ce.view(batch_size, time_steps)
    if step_weights is None:
        return ce.mean()
    weights = step_weights.view(1, -1)
    denom = weights.sum().clamp_min(1e-8)
    return (ce * weights).sum() / (denom * batch_size)


def _sequence_token_ce_loss(
    logits_seq: torch.Tensor,
    labels_seq: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    batch_size, time_steps, n_classes = logits_seq.shape
    ce = F.cross_entropy(
        logits_seq.reshape(batch_size * time_steps, n_classes),
        labels_seq.reshape(batch_size * time_steps),
        reduction="none",
    ).view(batch_size, time_steps)
    denom = mask.sum().clamp_min(1.0)
    return (ce * mask).sum() / denom


def _sequence_frame_error_rate(
    logits_seq: torch.Tensor,
    labels_seq: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    preds = torch.argmax(logits_seq, dim=-1)
    correct = ((preds == labels_seq).to(mask.dtype) * mask).sum()
    denom = mask.sum().clamp_min(1.0)
    acc = float((correct / denom).item())
    return 1.0 - acc


def _clip_tensor_grads(grads: list[torch.Tensor], max_norm: float) -> None:
    if max_norm <= 0:
        return
    total_norm_sq = torch.zeros((), device=grads[0].device, dtype=grads[0].dtype)
    for g in grads:
        total_norm_sq = total_norm_sq + g.pow(2).sum()
    total_norm = torch.sqrt(total_norm_sq).clamp_min(1e-12)
    if float(total_norm.item()) <= max_norm:
        return
    scale = max_norm / float(total_norm.item())
    for g in grads:
        g.mul_(scale)


class _SurrogateSpikeFn(Function):
    @staticmethod
    def forward(ctx, membrane_minus_threshold: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(membrane_minus_threshold)
        return (membrane_minus_threshold >= 0).to(membrane_minus_threshold.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor]:
        (membrane_minus_threshold,) = ctx.saved_tensors
        surrogate_grad = torch.clamp(1.0 - torch.abs(membrane_minus_threshold), min=0.0)
        return grad_output * surrogate_grad


class COLALIFClassifier:
    def __init__(
        self,
        input_size: int,
        hidden_layers: Sequence[int] | int,
        output_size: int,
        eta: float,
        device: torch.device,
        recurrent: bool = True,
        beta_mem: float = 0.95,
        v_th: float = 1.0,
        surrogate_scale: float = 1.0,
        alpha_rho: float = 0.995,
        mu_rho: float = 0.98,
        mu_cap: float = 0.99,
        denom_floor: float = 1e-3,
        max_grad_norm: float = 5.0,
        unit_type: str = "snu",
        spike_encode: str = "rate",
    ) -> None:
        self.input_size = int(input_size)
        self.hidden_layers = parse_hidden_layers(hidden_layers)
        self.model_layers = [*self.hidden_layers]
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.device = device
        self.recurrent = bool(recurrent)
        self.beta_mem = float(beta_mem)
        self.v_th = float(v_th)
        self.surrogate_scale = float(surrogate_scale)
        self.alpha_rho = float(alpha_rho)
        self.mu_rho = float(mu_rho)
        self.mu_cap = float(mu_cap)
        self.denom_floor = float(denom_floor)
        self.max_grad_norm = float(max_grad_norm)
        self.cola_rule = build_snn_cola_rule(
            alpha_rho=self.alpha_rho,
            mu_rho=self.mu_rho,
            mu_cap=self.mu_cap,
            denom_floor=self.denom_floor,
        )
        self.unit_type = str(unit_type).lower()
        if self.unit_type not in {"snu", "ssnu"}:
            raise ValueError(f"Unsupported unit_type={unit_type!r}; expected 'snu' or 'ssnu'.")
        self.spike_encode = str(spike_encode).lower()
        if self.spike_encode not in {"rate", "bernoulli"}:
            raise ValueError(f"Unsupported spike_encode={spike_encode!r}; expected 'rate' or 'bernoulli'.")

        self.W_in: list[torch.Tensor] = []
        self.W_rec: list[torch.Tensor] = []
        self.b_h: list[torch.Tensor] = []

        prev_dim = self.input_size
        for h in self.model_layers:
            in_std = 1.0 / math.sqrt(max(1, prev_dim))
            rec_std = 1.0 / math.sqrt(max(1, h))
            self.W_in.append(torch.randn(h, prev_dim, device=self.device) * in_std)
            self.W_rec.append(torch.randn(h, h, device=self.device) * rec_std)
            self.b_h.append(torch.zeros(h, device=self.device))
            prev_dim = h
        out_std = 1.0 / math.sqrt(max(1, prev_dim))
        self.W_out = torch.randn(self.output_size, prev_dim, device=self.device) * out_std
        self.b_out = torch.zeros(self.output_size, device=self.device)
        self.reset_learning_state()

    def clone_params(self) -> Dict[str, Any]:
        return {
            "W_in": [w.detach().clone() for w in self.W_in],
            "W_rec": [w.detach().clone() for w in self.W_rec],
            "b_h": [b.detach().clone() for b in self.b_h],
            "W_out": self.W_out.detach().clone(),
            "b_out": self.b_out.detach().clone(),
        }

    def load_params(self, params: Dict[str, Any]) -> None:
        with torch.no_grad():
            for dst, src in zip(self.W_in, params["W_in"]):
                dst.copy_(src.to(self.device))
            for dst, src in zip(self.W_rec, params["W_rec"]):
                dst.copy_(src.to(self.device))
            for dst, src in zip(self.b_h, params["b_h"]):
                dst.copy_(src.to(self.device))
            self.W_out.copy_(params["W_out"].to(self.device))
            self.b_out.copy_(params["b_out"].to(self.device))

    def initialize_weights_with_gain(self, gain: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            for h, w_rec in zip(self.model_layers, self.W_rec):
                std = float(gain) / math.sqrt(max(1, h))
                rec = rng.standard_normal((h, h), dtype=np.float32) * std
                w_rec.copy_(torch.from_numpy(rec).to(self.device))

    def reset_learning_state(self) -> None:
        self.cola_states = [self.cola_rule.build_state((h,), device=self.device) for h in self.model_layers]
        self.alpha_num = [state.alpha_num for state in self.cola_states]
        self.alpha_den = [state.alpha_den for state in self.cola_states]
        self.alpha_hat = [state.alpha_hat for state in self.cola_states]
        self.s_a2 = [state.loop_a2 for state in self.cola_states]
        self.s_ab = [state.loop_ab for state in self.cola_states]
        self.mu = [state.loop_gain for state in self.cola_states]

    def surrogate_grad(self, x: torch.Tensor) -> torch.Tensor:
        return self.surrogate_scale * torch.clamp(1.0 - torch.abs(x), min=0.0)

    def _unit_output(self, v: torch.Tensor) -> torch.Tensor:
        if self.unit_type == "ssnu":
            return torch.sigmoid(v - self.v_th)
        return (v >= self.v_th).to(v.dtype)

    def _unit_slope(self, v: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.unit_type == "ssnu":
            return y * (1.0 - y)
        return self.surrogate_grad(v - self.v_th)

    def _membrane_update(self, v_prev: torch.Tensor, h_prev: torch.Tensor, i_t: torch.Tensor) -> torch.Tensor:
        # Match the MNIST SNU/sSNU setting: v_t = d * v_{t-1} * (1 - h_{t-1}) + g(input_t), with d=0.9.
        return self.beta_mem * v_prev * (1.0 - h_prev) + i_t

    def _preact_transform(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def _input_step(self, rates: torch.Tensor) -> torch.Tensor:
        if self.spike_encode == "bernoulli":
            return torch.bernoulli(rates)
        return rates

    def _unit_reset(self, y: torch.Tensor) -> torch.Tensor:
        if self.unit_type == "ssnu":
            return torch.zeros_like(y)
        return y * self.v_th

    @torch.no_grad()
    def forward_logits_sequence(self, rates: torch.Tensor, time_steps: int) -> torch.Tensor:
        batch_size = int(rates.shape[0])
        v = [torch.zeros(batch_size, h, device=self.device) for h in self.model_layers]
        spikes_prev = [torch.zeros(batch_size, h, device=self.device) for h in self.model_layers]
        logits_steps = []
        for _ in range(time_steps):
            x_t = self._input_step(rates)
            for i, _ in enumerate(self.model_layers):
                i_t = F.linear(x_t, self.W_in[i], self.b_h[i])
                if self.recurrent:
                    i_t = i_t + F.linear(spikes_prev[i], self.W_rec[i], None)
                i_t = self._preact_transform(i_t)
                v_t = self._membrane_update(v[i], spikes_prev[i], i_t)
                spikes_t = self._unit_output(v_t)
                v[i] = v_t
                spikes_prev[i] = spikes_t
                x_t = spikes_t
            logits_steps.append(F.linear(x_t, self.W_out, self.b_out))
        return torch.stack(logits_steps, dim=1)

    def train_batch(
        self,
        rates: torch.Tensor,
        labels: torch.Tensor,
        time_steps: int,
        step_weights: torch.Tensor | None,
    ) -> tuple[float, torch.Tensor]:
        batch_size = int(rates.shape[0])
        if step_weights is None:
            w = torch.ones(time_steps, dtype=rates.dtype, device=self.device)
        else:
            w = step_weights
        weight_norm = w.sum().clamp_min(1e-8)

        v = [torch.zeros(batch_size, h, device=self.device) for h in self.model_layers]
        spikes_prev = [torch.zeros(batch_size, h, device=self.device) for h in self.model_layers]
        y_onehot = F.one_hot(labels, num_classes=self.output_size).to(dtype=rates.dtype)

        prev_delta: list[torch.Tensor | None] = [None for _ in self.model_layers]
        prev_feedback: list[torch.Tensor | None] = [None for _ in self.model_layers]
        prev_sg: list[torch.Tensor | None] = [None for _ in self.model_layers]

        total_loss = 0.0
        agg_logits = torch.zeros(batch_size, self.output_size, dtype=rates.dtype, device=self.device)

        for t in range(time_steps):
            step_scale = w[t] / weight_norm
            spikes_prev_step = [s for s in spikes_prev]
            layer_inputs: list[torch.Tensor] = []
            layer_spikes: list[torch.Tensor] = []
            layer_sg: list[torch.Tensor] = []

            x_t = self._input_step(rates)
            for i, _ in enumerate(self.model_layers):
                layer_inputs.append(x_t)
                i_t = F.linear(x_t, self.W_in[i], self.b_h[i])
                if self.recurrent:
                    i_t = i_t + F.linear(spikes_prev[i], self.W_rec[i], None)
                i_t = self._preact_transform(i_t)
                v_t = self._membrane_update(v[i], spikes_prev[i], i_t)
                spikes_t = self._unit_output(v_t)
                sg_t = self._unit_slope(v_t, spikes_t)
                v[i] = v_t
                spikes_prev[i] = spikes_t
                layer_spikes.append(spikes_t)
                layer_sg.append(sg_t)
                x_t = spikes_t

            logits_t = F.linear(layer_spikes[-1], self.W_out, self.b_out)
            agg_logits = agg_logits + step_scale * logits_t
            ce_t = F.cross_entropy(logits_t, labels, reduction="mean")
            total_loss += float((step_scale * ce_t).item())

            probs_t = F.softmax(logits_t, dim=1)
            d_l_do = (probs_t - y_onehot) * step_scale
            feedback = torch.matmul(d_l_do, self.W_out)

            scale = max(1.0, float(batch_size))
            d_w_out = torch.matmul(d_l_do.t(), layer_spikes[-1]) / scale
            d_b_out = d_l_do.mean(dim=0)

            d_w_in_list: list[torch.Tensor] = [torch.zeros_like(wi) for wi in self.W_in]
            d_w_rec_list: list[torch.Tensor] = [torch.zeros_like(wr) for wr in self.W_rec]
            d_b_h_list: list[torch.Tensor] = [torch.zeros_like(bh) for bh in self.b_h]

            for i in reversed(range(len(self.model_layers))):
                sg = layer_sg[i]
                d_l_dx = sg * feedback

                state = self.cola_states[i]
                delta_tilde = self.cola_rule.closed_form_delta(d_l_dx, sg, state.loop_gain.unsqueeze(0))
                self.cola_rule.update_alpha(state, delta_tilde, prev_delta[i])

                d_w_in_list[i] = torch.matmul(delta_tilde.t(), layer_inputs[i]) / scale
                if self.recurrent:
                    d_w_rec_list[i] = torch.matmul(delta_tilde.t(), spikes_prev_step[i]) / scale
                d_b_h_list[i] = delta_tilde.mean(dim=0)

                self.cola_rule.update_loop_gain_standard(
                    state,
                    feedback,
                    sg,
                    prev_feedback[i],
                    prev_sg[i],
                )

                prev_delta[i] = delta_tilde.detach()
                prev_feedback[i] = feedback.detach()
                prev_sg[i] = sg.detach()

                if i > 0:
                    feedback = torch.matmul(delta_tilde, self.W_in[i])

            grads: list[torch.Tensor] = []
            grads.extend(d_w_in_list)
            grads.extend(d_w_rec_list)
            grads.extend(d_b_h_list)
            grads.extend([d_w_out, d_b_out])
            _clip_tensor_grads(grads, self.max_grad_norm)

            with torch.no_grad():
                for i in range(len(self.model_layers)):
                    self.W_in[i].add_(-self.eta * d_w_in_list[i])
                    self.W_rec[i].add_(-self.eta * d_w_rec_list[i])
                    self.b_h[i].add_(-self.eta * d_b_h_list[i])
                self.W_out.add_(-self.eta * d_w_out)
                self.b_out.add_(-self.eta * d_b_out)

        preds = torch.argmax(agg_logits, dim=1)
        return total_loss, preds

    def train_epoch(
        self,
        loader: DataLoader,
        time_steps: int,
        step_weights: torch.Tensor | None,
    ) -> tuple[float, float]:
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for rates_cpu, labels_cpu in loader:
            rates = rates_cpu.to(self.device, non_blocking=True)
            labels = labels_cpu.to(self.device, non_blocking=True)
            loss, preds = self.train_batch(rates, labels, time_steps, step_weights)
            batch_size = int(labels.shape[0])
            total_loss += loss * batch_size
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size
        if total_samples <= 0:
            return 0.0, 0.0
        return total_loss / total_samples, total_correct / total_samples

    @torch.no_grad()
    def evaluate_loader(
        self,
        loader: DataLoader,
        time_steps: int,
        step_weights: torch.Tensor | None,
    ) -> tuple[float, float]:
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for rates_cpu, labels_cpu in loader:
            rates = rates_cpu.to(self.device, non_blocking=True)
            labels = labels_cpu.to(self.device, non_blocking=True)
            logits_seq = self.forward_logits_sequence(rates, time_steps)
            loss = _sequence_ce_loss(logits_seq, labels, step_weights)
            pred_logits = _aggregate_logits(logits_seq, step_weights)
            preds = torch.argmax(pred_logits, dim=1)
            batch_size = int(labels.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size
        if total_samples <= 0:
            return 0.0, 0.0
        return total_loss / total_samples, total_correct / total_samples


class BPTTLIFClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_layers: Sequence[int] | int,
        output_size: int,
        recurrent: bool = True,
        beta_mem: float = 0.95,
        v_th: float = 1.0,
        unit_type: str = "snu",
        spike_encode: str = "rate",
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_layers = parse_hidden_layers(hidden_layers)
        self.model_layers = [*self.hidden_layers]
        self.output_size = int(output_size)
        self.recurrent = bool(recurrent)
        self.beta_mem = float(beta_mem)
        self.v_th = float(v_th)
        self.unit_type = str(unit_type).lower()
        if self.unit_type not in {"snu", "ssnu"}:
            raise ValueError(f"Unsupported unit_type={unit_type!r}; expected 'snu' or 'ssnu'.")
        self.spike_encode = str(spike_encode).lower()
        if self.spike_encode not in {"rate", "bernoulli"}:
            raise ValueError(f"Unsupported spike_encode={spike_encode!r}; expected 'rate' or 'bernoulli'.")

        self.w_in = nn.ParameterList()
        self.w_rec = nn.ParameterList()
        self.b_h = nn.ParameterList()

        prev_dim = self.input_size
        for h in self.model_layers:
            w_in = nn.Parameter(torch.empty(h, prev_dim))
            w_rec = nn.Parameter(torch.empty(h, h))
            b_h = nn.Parameter(torch.zeros(h))
            nn.init.normal_(w_in, mean=0.0, std=1.0 / math.sqrt(max(1, prev_dim)))
            nn.init.normal_(w_rec, mean=0.0, std=1.0 / math.sqrt(max(1, h)))
            self.w_in.append(w_in)
            self.w_rec.append(w_rec)
            self.b_h.append(b_h)
            prev_dim = h
        self.w_out = nn.Parameter(torch.empty(self.output_size, prev_dim))
        self.b_out = nn.Parameter(torch.zeros(self.output_size))
        nn.init.normal_(self.w_out, mean=0.0, std=1.0 / math.sqrt(max(1, prev_dim)))

    def initialize_weights_with_gain(self, gain: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            for h, w_rec in zip(self.model_layers, self.w_rec):
                std = float(gain) / math.sqrt(max(1, h))
                rec = rng.standard_normal((h, h), dtype=np.float32) * std
                w_rec.copy_(torch.from_numpy(rec).to(w_rec.device))

    def load_from_manual_params(self, params: Dict[str, Any]) -> None:
        with torch.no_grad():
            for dst, src in zip(self.w_in, params["W_in"]):
                dst.copy_(src.to(dst.device))
            for dst, src in zip(self.w_rec, params["W_rec"]):
                dst.copy_(src.to(dst.device))
            for dst, src in zip(self.b_h, params["b_h"]):
                dst.copy_(src.to(dst.device))
            self.w_out.copy_(params["W_out"].to(self.w_out.device))
            self.b_out.copy_(params["b_out"].to(self.b_out.device))

    def _input_step(self, rates: torch.Tensor) -> torch.Tensor:
        if self.spike_encode == "bernoulli":
            return torch.bernoulli(rates)
        return rates

    def _preact_transform(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def forward_logits_sequence(self, rates: torch.Tensor, time_steps: int) -> torch.Tensor:
        batch_size = int(rates.shape[0])
        v = [torch.zeros(batch_size, h, device=rates.device) for h in self.model_layers]
        spikes_prev = [torch.zeros(batch_size, h, device=rates.device) for h in self.model_layers]
        logits_steps = []
        for _ in range(time_steps):
            x_t = self._input_step(rates)
            for i, _ in enumerate(self.model_layers):
                i_t = F.linear(x_t, self.w_in[i], self.b_h[i])
                if self.recurrent:
                    i_t = i_t + F.linear(spikes_prev[i], self.w_rec[i], None)
                i_t = self._preact_transform(i_t)
                v_t = self.beta_mem * v[i] * (1.0 - spikes_prev[i]) + i_t
                if self.unit_type == "ssnu":
                    spikes_t = torch.sigmoid(v_t - self.v_th)
                else:
                    spikes_t = _SurrogateSpikeFn.apply(v_t - self.v_th)
                v[i] = v_t
                spikes_prev[i] = spikes_t
                x_t = spikes_t
            logits_steps.append(F.linear(x_t, self.w_out, self.b_out))
        return torch.stack(logits_steps, dim=1)


def _train_bptt_epoch(
    model: BPTTLIFClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    time_steps: int,
    step_weights: torch.Tensor | None,
    max_grad_norm: float,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for rates_cpu, labels_cpu in loader:
        rates = rates_cpu.to(device, non_blocking=True)
        labels = labels_cpu.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits_seq = model.forward_logits_sequence(rates, time_steps)
        loss = _sequence_ce_loss(logits_seq, labels, step_weights)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        pred_logits = _aggregate_logits(logits_seq.detach(), step_weights)
        preds = torch.argmax(pred_logits, dim=1)
        batch_size = int(labels.shape[0])
        total_loss += float(loss.item()) * batch_size
        total_correct += int((preds == labels).sum().item())
        total_samples += batch_size
    if total_samples <= 0:
        return 0.0, 0.0
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def _evaluate_bptt(
    model: BPTTLIFClassifier,
    loader: DataLoader,
    time_steps: int,
    step_weights: torch.Tensor | None,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for rates_cpu, labels_cpu in loader:
        rates = rates_cpu.to(device, non_blocking=True)
        labels = labels_cpu.to(device, non_blocking=True)
        logits_seq = model.forward_logits_sequence(rates, time_steps)
        loss = _sequence_ce_loss(logits_seq, labels, step_weights)
        pred_logits = _aggregate_logits(logits_seq, step_weights)
        preds = torch.argmax(pred_logits, dim=1)
        batch_size = int(labels.shape[0])
        total_loss += float(loss.item()) * batch_size
        total_correct += int((preds == labels).sum().item())
        total_samples += batch_size
    if total_samples <= 0:
        return 0.0, 0.0
    return total_loss / total_samples, total_correct / total_samples


def scan_gains_classification(
    gains: np.ndarray,
    build_model,
    train_inputs: torch.Tensor,
    train_labels: torch.Tensor,
    val_inputs: torch.Tensor,
    val_labels: torch.Tensor,
    batch_size: int,
    scan_epochs: int,
    time_steps: int,
    step_weights: torch.Tensor | None,
    seed: int,
    scan_limit: int = 0,
    eval_name: str = "val",
) -> tuple[float, Dict[str, Any], Dict[str, float]]:
    """Choose the best gain with a short training scan on a fixed data order."""
    rng = np.random.default_rng(seed)
    if 0 < scan_limit < int(train_inputs.shape[0]):
        idx = rng.permutation(int(train_inputs.shape[0]))[: int(scan_limit)]
        train_inputs = train_inputs[torch.as_tensor(idx, dtype=torch.long)]
        train_labels = train_labels[torch.as_tensor(idx, dtype=torch.long)]

    # Keep a fixed mini-batch order across gains so the scan compares only the
    # gain and not a different stochastic batch ordering.
    perm = rng.permutation(int(train_inputs.shape[0]))
    train_inputs = train_inputs[torch.as_tensor(perm, dtype=torch.long)]
    train_labels = train_labels[torch.as_tensor(perm, dtype=torch.long)]
    train_loader = _build_loader(train_inputs, train_labels, batch_size=batch_size, shuffle=False)
    val_loader = _build_loader(val_inputs, val_labels, batch_size=batch_size, shuffle=False)

    best_gain = float(np.asarray(gains).ravel()[0])
    best_params: Dict[str, Any] | None = None
    best_val_acc = -float("inf")
    best_val_loss = float("inf")
    base_params = build_model().clone_params()

    for gain in np.asarray(gains).ravel():
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        init_model: COLALIFClassifier = build_model()
        init_model.load_params(base_params)
        init_model.initialize_weights_with_gain(float(gain), seed=seed)
        init_params = init_model.clone_params()

        model: COLALIFClassifier = build_model()
        model.load_params(init_params)
        model.reset_learning_state()
        for _ in range(max(1, int(scan_epochs))):
            model.train_epoch(train_loader, time_steps, step_weights)
        val_loss, val_acc = model.evaluate_loader(val_loader, time_steps, step_weights)
        print(f"[scan] gain={float(gain):.4f} | {eval_name}_acc={val_acc:.4f} | {eval_name}_loss={val_loss:.4f}")

        better = val_acc > best_val_acc + 1e-8 or (abs(val_acc - best_val_acc) <= 1e-8 and val_loss < best_val_loss)
        if better:
            best_gain = float(gain)
            best_val_acc = float(val_acc)
            best_val_loss = float(val_loss)
            best_params = init_params

    if best_params is None:
        raise RuntimeError("Gain scan failed to produce a best model.")
    best_stats = {
        "val_acc": float(best_val_acc),
        "val_loss": float(best_val_loss),
        "eval_acc": float(best_val_acc),
        "eval_loss": float(best_val_loss),
    }
    return best_gain, best_params, best_stats


def _serialize_tensor_dict(params: Dict[str, Any]) -> Dict[str, Any]:
    def _to_jsonable(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {k: _to_jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_to_jsonable(v) for v in value]
        return value

    return {k: _to_jsonable(v) for k, v in params.items()}


def _write_run_artifacts(
    output_dir: Path,
    run_config: Dict[str, Any],
    scan_result: Dict[str, Any],
    results: Dict[str, Dict[str, Any]],
    history: Dict[str, list[Dict[str, Any]]],
) -> None:
    """Persist the scan result, final metrics, and epoch history for one run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    (output_dir / "scan.json").write_text(json.dumps(scan_result, indent=2), encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    eval_split = str(run_config.get("eval_split", "val"))
    lines = [f"model,epoch,train_loss,train_acc,{eval_split}_loss,{eval_split}_acc"]
    for model_name, rows in history.items():
        for row in rows:
            eval_loss = float(row.get("eval_loss", row.get("val_loss", 0.0)))
            eval_acc = float(row.get("eval_acc", row.get("val_acc", 0.0)))
            lines.append(
                f"{model_name},{row['epoch']},{row['train_loss']:.8f},{row['train_acc']:.8f},"
                f"{eval_loss:.8f},{eval_acc:.8f}"
            )
    (output_dir / "history.csv").write_text("\n".join(lines), encoding="utf-8")


def run_classification_task(task_data: Dict[str, Any], args: argparse.Namespace, gains: np.ndarray) -> None:
    """Run the SNN classification pipeline from gain scan through final evaluation."""
    set_global_seed(int(getattr(args, "seed", 0)))

    train_images_np = task_data["train_images"]
    train_labels_np = task_data["train_labels"]
    test_images_np = task_data["test_images"]
    test_labels_np = task_data["test_labels"]
    output_size = int(task_data["output_size"])

    train_steps = int(getattr(args, "train_steps", getattr(args, "steps", 12)))
    eval_steps = int(getattr(args, "test_steps", train_steps))

    train_time_weighting = task_data.get(
        "train_time_weighting",
        getattr(args, "train_time_weighting", task_data.get("time_weighting", getattr(args, "time_weighting", "none"))),
    )
    eval_time_weighting = task_data.get(
        "eval_time_weighting",
        getattr(args, "eval_time_weighting", "none"),
    )

    train_step_weights_np = build_time_weights(train_steps, train_time_weighting)
    eval_step_weights_np = build_time_weights(eval_steps, eval_time_weighting)
    train_step_weights = (
        torch.as_tensor(train_step_weights_np, dtype=torch.float32, device=DEFAULT_DEVICE)
        if train_step_weights_np is not None
        else None
    )
    eval_step_weights = (
        torch.as_tensor(eval_step_weights_np, dtype=torch.float32, device=DEFAULT_DEVICE)
        if eval_step_weights_np is not None
        else None
    )

    train_inputs = torch.as_tensor(train_images_np.reshape(train_images_np.shape[0], -1), dtype=torch.float32)
    test_inputs = torch.as_tensor(test_images_np.reshape(test_images_np.shape[0], -1), dtype=torch.float32)
    train_inputs = torch.clamp(train_inputs, min=0.0, max=1.0)
    test_inputs = torch.clamp(test_inputs, min=0.0, max=1.0)
    train_labels = torch.as_tensor(train_labels_np, dtype=torch.long)
    test_labels = torch.as_tensor(test_labels_np, dtype=torch.long)

    paper_eval = bool(getattr(args, "paper_eval", False))
    rng = np.random.default_rng(int(getattr(args, "seed", 0)))
    if paper_eval:
        tr_inputs, tr_labels = train_inputs, train_labels
        eval_inputs, eval_labels = test_inputs, test_labels
        eval_split = "test"
    else:
        tr_inputs, tr_labels, eval_inputs, eval_labels = split_train_val(train_inputs, train_labels, 0.1, rng)
        eval_split = "val"
    input_size = int(train_inputs.shape[1])
    task_label = str(task_data.get("task_name", getattr(args, "task", "SNN classification")))
    hidden_layers = parse_hidden_layers(
        getattr(args, "hidden_layers", None),
        fallback=int(getattr(args, "hidden", 256)),
    )
    recurrent = bool(getattr(args, "recurrent", False))
    unit_type = str(getattr(args, "unit_type", "snu")).lower()
    if unit_type not in {"snu", "ssnu"}:
        raise ValueError(f"Unsupported unit_type={unit_type!r}; expected 'snu' or 'ssnu'.")
    spike_encode = str(getattr(args, "spike_encode", "rate")).lower()
    if spike_encode not in {"rate", "bernoulli"}:
        raise ValueError(f"Unsupported spike_encode={spike_encode!r}; expected 'rate' or 'bernoulli'.")
    bptt_optimizer_name = str(getattr(args, "bptt_optimizer", "adam")).lower()
    if bptt_optimizer_name not in {"adam", "sgd", "rmsprop"}:
        raise ValueError(f"Unsupported bptt_optimizer={bptt_optimizer_name!r}")

    run_config: Dict[str, Any] = {
        "task_id": getattr(args, "task", None),
        "task_name": task_label,
        "task_type": "snn_classification",
        "seed": int(getattr(args, "seed", 0)),
        "device": str(DEFAULT_DEVICE),
        "epochs": int(getattr(args, "epochs", 0)),
        "scan_epochs": int(getattr(args, "scan_epochs", 0)),
        "batch_size": int(getattr(args, "batch_size", 0)),
        "hidden_layers": [int(h) for h in hidden_layers],
        "recurrent": bool(recurrent),
        "unit_type": unit_type,
        "spike_encode": spike_encode,
        "paper_eval": paper_eval,
        "eval_split": eval_split,
        "lr": float(getattr(args, "lr", 0.0)),
        "train_steps": int(train_steps),
        "eval_steps": int(eval_steps),
        "train_time_weighting": train_time_weighting,
        "eval_time_weighting": eval_time_weighting,
        "bptt_optimizer": bptt_optimizer_name,
        "scan_limit": int(getattr(args, "scan_limit", 0)),
        "input_size": int(input_size),
        "output_size": int(output_size),
        "train_size": int(tr_inputs.shape[0]),
        "val_size": int(0 if paper_eval else eval_inputs.shape[0]),
        "eval_size": int(eval_inputs.shape[0]),
        "test_size": int(test_inputs.shape[0]),
        "no_bptt": bool(getattr(args, "no_bptt", False)),
        "log_every": int(getattr(args, "log_every", 1)),
        "gains": [float(x) for x in np.asarray(gains).ravel().tolist()],
    }

    def build_cola() -> COLALIFClassifier:
        return COLALIFClassifier(
            input_size=input_size,
            hidden_layers=hidden_layers,
            output_size=output_size,
            eta=float(args.lr),
            device=DEFAULT_DEVICE,
            recurrent=recurrent,
            unit_type=unit_type,
            spike_encode=spike_encode,
            max_grad_norm=5.0,
        )

    scan_limit = int(getattr(args, "scan_limit", 0))
    best_gain, init_params, scan_stats = scan_gains_classification(
        gains=np.asarray(gains, dtype=np.float32),
        build_model=build_cola,
        train_inputs=tr_inputs,
        train_labels=tr_labels,
        val_inputs=eval_inputs,
        val_labels=eval_labels,
        batch_size=int(args.batch_size),
        scan_epochs=int(args.scan_epochs),
        time_steps=train_steps,
        step_weights=train_step_weights,
        seed=int(args.seed),
        scan_limit=scan_limit,
        eval_name=eval_split,
    )
    scan_acc = float(scan_stats.get("eval_acc", scan_stats["val_acc"]))
    scan_loss = float(scan_stats.get("eval_loss", scan_stats["val_loss"]))
    print(
        f"[scan] best_gain={best_gain:.4f} | {eval_split}_acc={scan_acc:.4f} "
        f"| {eval_split}_loss={scan_loss:.4f}"
    )

    train_loader = _build_loader(tr_inputs, tr_labels, batch_size=int(args.batch_size), shuffle=True)
    eval_loader = _build_loader(eval_inputs, eval_labels, batch_size=int(args.batch_size), shuffle=False)
    test_loader = _build_loader(test_inputs, test_labels, batch_size=int(args.batch_size), shuffle=False)

    models: Dict[str, Any] = {"COLA-SNN": build_cola()}
    if not bool(getattr(args, "no_bptt", False)):
        models["BPTT-SNN"] = BPTTLIFClassifier(
            input_size=input_size,
            hidden_layers=hidden_layers,
            output_size=output_size,
            recurrent=recurrent,
            unit_type=unit_type,
            spike_encode=spike_encode,
        ).to(DEFAULT_DEVICE)

    results: Dict[str, Dict[str, Any]] = {}
    history: Dict[str, list[Dict[str, Any]]] = {}
    log_every_cfg = int(getattr(args, "log_every", 1))
    if log_every_cfg <= 0:
        log_every = max(1, int(getattr(args, "epochs", 1)) // 5)
    else:
        log_every = log_every_cfg

    for name, model in models.items():
        print(f"[train] {name}")
        best_state = None
        best_epoch = 0
        best_val_acc = -float("inf")
        best_val_loss = float("inf")
        rows: list[Dict[str, Any]] = []

        if isinstance(model, COLALIFClassifier):
            model.load_params(init_params)
            model.reset_learning_state()
            final_eval_loss = 0.0
            final_eval_acc = 0.0
            for epoch in range(1, int(args.epochs) + 1):
                train_loss, train_acc = model.train_epoch(train_loader, train_steps, train_step_weights)
                eval_loss, eval_acc = model.evaluate_loader(eval_loader, eval_steps, eval_step_weights)
                final_eval_loss = float(eval_loss)
                final_eval_acc = float(eval_acc)
                rows.append(
                    {
                        "epoch": epoch,
                        "train_loss": float(train_loss),
                        "train_acc": float(train_acc),
                        "val_loss": float(eval_loss),
                        "val_acc": float(eval_acc),
                        "eval_loss": float(eval_loss),
                        "eval_acc": float(eval_acc),
                    }
                )
                if not paper_eval:
                    better = eval_acc > best_val_acc + 1e-8 or (
                        abs(eval_acc - best_val_acc) <= 1e-8 and eval_loss < best_val_loss
                    )
                    if better:
                        best_val_acc = float(eval_acc)
                        best_val_loss = float(eval_loss)
                        best_epoch = epoch
                        best_state = model.clone_params()
                if epoch == 1 or epoch == int(args.epochs) or epoch % log_every == 0:
                    print(
                        f"  epoch {epoch:03d} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                        f"| {eval_split}_loss={eval_loss:.4f} {eval_split}_acc={eval_acc:.4f}"
                    )
            if paper_eval:
                test_loss, test_acc = final_eval_loss, final_eval_acc
                best_epoch = int(getattr(args, "epochs", 0))
                best_val_acc = float(final_eval_acc)
                best_val_loss = float(final_eval_loss)
            else:
                if best_state is not None:
                    model.load_params(best_state)
                test_loss, test_acc = model.evaluate_loader(test_loader, eval_steps, eval_step_weights)
            results[name] = {
                "best_epoch": int(best_epoch),
                "best_val_acc": float(best_val_acc),
                "best_val_loss": float(best_val_loss),
                "best_eval_acc": float(best_val_acc),
                "best_eval_loss": float(best_val_loss),
                "eval_split": eval_split,
                "test_acc": float(test_acc),
                "test_loss": float(test_loss),
            }
        else:
            assert isinstance(model, BPTTLIFClassifier)
            model.load_from_manual_params(init_params)
            if bptt_optimizer_name == "sgd":
                optimizer = torch.optim.SGD(model.parameters(), lr=float(args.lr))
            elif bptt_optimizer_name == "rmsprop":
                optimizer = torch.optim.RMSprop(model.parameters(), lr=float(args.lr), alpha=0.95, eps=1e-8)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr))
            final_eval_loss = 0.0
            final_eval_acc = 0.0
            for epoch in range(1, int(args.epochs) + 1):
                train_loss, train_acc = _train_bptt_epoch(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    time_steps=train_steps,
                    step_weights=train_step_weights,
                    max_grad_norm=5.0,
                    device=DEFAULT_DEVICE,
                )
                eval_loss, eval_acc = _evaluate_bptt(
                    model=model,
                    loader=eval_loader,
                    time_steps=eval_steps,
                    step_weights=eval_step_weights,
                    device=DEFAULT_DEVICE,
                )
                final_eval_loss = float(eval_loss)
                final_eval_acc = float(eval_acc)
                rows.append(
                    {
                        "epoch": epoch,
                        "train_loss": float(train_loss),
                        "train_acc": float(train_acc),
                        "val_loss": float(eval_loss),
                        "val_acc": float(eval_acc),
                        "eval_loss": float(eval_loss),
                        "eval_acc": float(eval_acc),
                    }
                )
                if not paper_eval:
                    better = eval_acc > best_val_acc + 1e-8 or (
                        abs(eval_acc - best_val_acc) <= 1e-8 and eval_loss < best_val_loss
                    )
                    if better:
                        best_val_acc = float(eval_acc)
                        best_val_loss = float(eval_loss)
                        best_epoch = epoch
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch == 1 or epoch == int(args.epochs) or epoch % log_every == 0:
                    print(
                        f"  epoch {epoch:03d} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                        f"| {eval_split}_loss={eval_loss:.4f} {eval_split}_acc={eval_acc:.4f}"
                    )
            if paper_eval:
                test_loss, test_acc = final_eval_loss, final_eval_acc
                best_epoch = int(getattr(args, "epochs", 0))
                best_val_acc = float(final_eval_acc)
                best_val_loss = float(final_eval_loss)
            else:
                if best_state is not None:
                    model.load_state_dict({k: v.to(DEFAULT_DEVICE) for k, v in best_state.items()})
                test_loss, test_acc = _evaluate_bptt(
                    model=model,
                    loader=test_loader,
                    time_steps=eval_steps,
                    step_weights=eval_step_weights,
                    device=DEFAULT_DEVICE,
                )
            results[name] = {
                "best_epoch": int(best_epoch),
                "best_val_acc": float(best_val_acc),
                "best_val_loss": float(best_val_loss),
                "best_eval_acc": float(best_val_acc),
                "best_eval_loss": float(best_val_loss),
                "eval_split": eval_split,
                "test_acc": float(test_acc),
                "test_loss": float(test_loss),
            }

        history[name] = rows
        best_eval_acc = float(results[name]["best_eval_acc"])
        if eval_split == "test":
            print(f"[done] {name} | final_test_acc={results[name]['test_acc']:.4f}")
        else:
            print(f"[done] {name} | best_{eval_split}_acc={best_eval_acc:.4f} | test_acc={results[name]['test_acc']:.4f}")

    if bool(getattr(args, "plot", True)):
        plot_path = getattr(args, "plot_path", None)
        if plot_path:
            output_dir = Path(plot_path)
        else:
            task_id = str(getattr(args, "task", "snn_task"))
            output_dir = PROJECT_ROOT / "plots" / f"snn_{task_id}"
        scan_result = {
            "best_gain": float(best_gain),
            "stats": scan_stats,
            "init_params": _serialize_tensor_dict(init_params),
        }
        _write_run_artifacts(
            output_dir=output_dir,
            run_config=run_config,
            scan_result=scan_result,
            results=results,
            history=history,
        )
        print(f"[output] saved artifacts to '{output_dir}'.")


class COLALIFRecognizer:
    def __init__(
        self,
        input_size: int,
        hidden_layers: Sequence[int] | int,
        output_size: int,
        eta: float,
        device: torch.device,
        recurrent: bool = True,
        beta_mem: float = 0.95,
        v_th: float = 1.0,
        surrogate_scale: float = 1.0,
        alpha_rho: float = 0.995,
        mu_rho: float = 0.98,
        mu_cap: float = 0.99,
        denom_floor: float = 1e-3,
        max_grad_norm: float = 5.0,
        rms_decay: float = 0.95,
        rms_eps: float = 1e-8,
        unit_type: str = "snu",
    ) -> None:
        self.input_size = int(input_size)
        self.hidden_layers = parse_hidden_layers(hidden_layers)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.device = device
        self.recurrent = bool(recurrent)
        self.beta_mem = float(beta_mem)
        self.v_th = float(v_th)
        self.surrogate_scale = float(surrogate_scale)
        self.alpha_rho = float(alpha_rho)
        self.mu_rho = float(mu_rho)
        self.mu_cap = float(mu_cap)
        self.denom_floor = float(denom_floor)
        self.max_grad_norm = float(max_grad_norm)
        self.rms_decay = float(rms_decay)
        self.rms_eps = float(rms_eps)
        self.cola_rule = build_snn_cola_rule(
            alpha_rho=self.alpha_rho,
            mu_rho=self.mu_rho,
            mu_cap=self.mu_cap,
            denom_floor=self.denom_floor,
        )
        self.unit_type = str(unit_type).lower()
        if self.unit_type not in {"snu", "ssnu"}:
            raise ValueError(f"Unsupported unit_type={unit_type!r}; expected 'snu' or 'ssnu'.")

        self.W_in: list[torch.Tensor] = []
        self.W_rec: list[torch.Tensor] = []
        self.b_h: list[torch.Tensor] = []

        prev_dim = self.input_size
        for h in self.hidden_layers:
            in_std = 1.0 / math.sqrt(max(1, prev_dim))
            rec_std = 1.0 / math.sqrt(max(1, h))
            self.W_in.append(torch.randn(h, prev_dim, device=self.device) * in_std)
            self.W_rec.append(torch.randn(h, h, device=self.device) * rec_std)
            self.b_h.append(torch.zeros(h, device=self.device))
            prev_dim = h

        out_std = 1.0 / math.sqrt(max(1, prev_dim))
        self.W_out = torch.randn(self.output_size, prev_dim, device=self.device) * out_std
        self.b_out = torch.zeros(self.output_size, device=self.device)

        self.rms_state: Dict[str, torch.Tensor] = {
            "W_in": [torch.zeros_like(w) for w in self.W_in],  # type: ignore[assignment]
            "W_rec": [torch.zeros_like(w) for w in self.W_rec],  # type: ignore[assignment]
            "b_h": [torch.zeros_like(b) for b in self.b_h],  # type: ignore[assignment]
            "W_out": torch.zeros_like(self.W_out),
            "b_out": torch.zeros_like(self.b_out),
        }
        self.reset_learning_state()

    def clone_params(self) -> Dict[str, Any]:
        return {
            "W_in": [w.detach().clone() for w in self.W_in],
            "W_rec": [w.detach().clone() for w in self.W_rec],
            "b_h": [b.detach().clone() for b in self.b_h],
            "W_out": self.W_out.detach().clone(),
            "b_out": self.b_out.detach().clone(),
        }

    def load_params(self, params: Dict[str, Any]) -> None:
        with torch.no_grad():
            for dst, src in zip(self.W_in, params["W_in"]):
                dst.copy_(src.to(self.device))
            for dst, src in zip(self.W_rec, params["W_rec"]):
                dst.copy_(src.to(self.device))
            for dst, src in zip(self.b_h, params["b_h"]):
                dst.copy_(src.to(self.device))
            self.W_out.copy_(params["W_out"].to(self.device))
            self.b_out.copy_(params["b_out"].to(self.device))

    def initialize_weights_with_gain(self, gain: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            for h, w_rec in zip(self.hidden_layers, self.W_rec):
                std = float(gain) / math.sqrt(max(1, h))
                rec = rng.standard_normal((h, h), dtype=np.float32) * std
                w_rec.copy_(torch.from_numpy(rec).to(self.device))

    def reset_learning_state(self) -> None:
        self.cola_states = [self.cola_rule.build_state((h,), device=self.device) for h in self.hidden_layers]
        self.alpha_num = [state.alpha_num for state in self.cola_states]
        self.alpha_den = [state.alpha_den for state in self.cola_states]
        self.alpha_hat = [state.alpha_hat for state in self.cola_states]
        self.s_a2 = [state.loop_a2 for state in self.cola_states]
        self.s_ab = [state.loop_ab for state in self.cola_states]
        self.mu = [state.loop_gain for state in self.cola_states]

    def surrogate_grad(self, x: torch.Tensor) -> torch.Tensor:
        return self.surrogate_scale * torch.clamp(1.0 - torch.abs(x), min=0.0)

    def _unit_output(self, v: torch.Tensor) -> torch.Tensor:
        if self.unit_type == "ssnu":
            return torch.sigmoid(v - self.v_th)
        return (v >= self.v_th).to(v.dtype)

    def _unit_slope(self, v: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.unit_type == "ssnu":
            return y * (1.0 - y)
        return self.surrogate_grad(v - self.v_th)

    def _membrane_update(self, v_prev: torch.Tensor, h_prev: torch.Tensor, i_t: torch.Tensor) -> torch.Tensor:
        # Match the OSTL SNU/sSNU state transition: v_t = beta * v_{t-1} * (1 - h_{t-1}) + input_t.
        return self.beta_mem * v_prev * (1.0 - h_prev) + i_t

    def _unit_reset(self, y: torch.Tensor) -> torch.Tensor:
        if self.unit_type == "ssnu":
            return torch.zeros_like(y)
        return y * self.v_th

    def _rmsprop_step(self, state: torch.Tensor, param: torch.Tensor, grad: torch.Tensor, step_eta: float) -> None:
        state.mul_(self.rms_decay).addcmul_(grad, grad, value=1.0 - self.rms_decay)
        denom = torch.sqrt(state).add_(self.rms_eps)
        param.add_(-float(step_eta) * grad / denom)

    @torch.no_grad()
    def forward_logits_sequence(self, features_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, _ = features_seq.shape
        v = [torch.zeros(batch_size, h, device=self.device) for h in self.hidden_layers]
        spikes_prev = [torch.zeros(batch_size, h, device=self.device) for h in self.hidden_layers]
        logits_steps = []
        for t in range(time_steps):
            active = mask[:, t].view(-1, 1)
            x_t = features_seq[:, t, :] * active
            for i, _ in enumerate(self.hidden_layers):
                i_t = F.linear(x_t, self.W_in[i], self.b_h[i])
                if self.recurrent:
                    i_t = i_t + F.linear(spikes_prev[i], self.W_rec[i], None)
                v_t = self._membrane_update(v[i], spikes_prev[i], i_t)
                spikes_t = self._unit_output(v_t) * active
                v[i] = v_t
                spikes_prev[i] = spikes_t
                x_t = spikes_t
            logits_t = F.linear(x_t, self.W_out, self.b_out)
            logits_steps.append(logits_t)
        return torch.stack(logits_steps, dim=1)

    def train_batch(
        self,
        features_seq: torch.Tensor,
        labels_seq: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[float, float]:
        batch_size, time_steps, _ = features_seq.shape
        token_norm = mask.sum().clamp_min(1.0)
        step_eta = self.eta / float(max(1, time_steps))

        v = [torch.zeros(batch_size, h, device=self.device) for h in self.hidden_layers]
        spikes_prev = [torch.zeros(batch_size, h, device=self.device) for h in self.hidden_layers]

        prev_delta: list[torch.Tensor | None] = [None for _ in self.hidden_layers]
        prev_feedback: list[torch.Tensor | None] = [None for _ in self.hidden_layers]
        prev_sg: list[torch.Tensor | None] = [None for _ in self.hidden_layers]

        total_loss = 0.0
        total_correct = 0.0

        for t in range(time_steps):
            active = mask[:, t].view(-1, 1)
            x_t = features_seq[:, t, :] * active
            y_t = labels_seq[:, t]
            spikes_prev_step = [s for s in spikes_prev]
            layer_inputs: list[torch.Tensor] = []
            layer_spikes: list[torch.Tensor] = []
            layer_sg: list[torch.Tensor] = []

            for i, _ in enumerate(self.hidden_layers):
                layer_inputs.append(x_t)
                i_t = F.linear(x_t, self.W_in[i], self.b_h[i])
                if self.recurrent:
                    i_t = i_t + F.linear(spikes_prev[i], self.W_rec[i], None)
                v_t = self._membrane_update(v[i], spikes_prev[i], i_t)
                spikes_t = self._unit_output(v_t) * active
                sg_t = self._unit_slope(v_t, spikes_t)
                v[i] = v_t
                spikes_prev[i] = spikes_t
                layer_spikes.append(spikes_t)
                layer_sg.append(sg_t)
                x_t = spikes_t

            logits_t = F.linear(layer_spikes[-1], self.W_out, self.b_out)
            ce_t = F.cross_entropy(logits_t, y_t, reduction="none")
            total_loss += float(((ce_t * mask[:, t]).sum() / token_norm).item())

            preds_t = torch.argmax(logits_t, dim=1)
            total_correct += float(
                ((preds_t == y_t).to(mask.dtype) * mask[:, t]).sum().item()
            )

            y_onehot = F.one_hot(y_t, num_classes=self.output_size).to(dtype=features_seq.dtype)
            probs_t = F.softmax(logits_t, dim=1)
            d_l_do = (probs_t - y_onehot) * active / token_norm
            feedback = torch.matmul(d_l_do, self.W_out)
            active_count = active.sum().clamp_min(1.0)

            d_w_out = torch.matmul(d_l_do.t(), layer_spikes[-1])
            d_b_out = d_l_do.sum(dim=0)
            d_w_in_list: list[torch.Tensor] = [torch.zeros_like(wi) for wi in self.W_in]
            d_w_rec_list: list[torch.Tensor] = [torch.zeros_like(wr) for wr in self.W_rec]
            d_b_h_list: list[torch.Tensor] = [torch.zeros_like(bh) for bh in self.b_h]

            for i in reversed(range(len(self.hidden_layers))):
                sg = layer_sg[i]
                d_l_dx = sg * feedback

                state = self.cola_states[i]
                delta_tilde = self.cola_rule.closed_form_delta(d_l_dx, sg, state.loop_gain.unsqueeze(0))
                self.cola_rule.update_alpha(state, delta_tilde, prev_delta[i], weights=active)

                d_w_in_list[i] = torch.matmul(delta_tilde.t(), layer_inputs[i])
                if self.recurrent:
                    d_w_rec_list[i] = torch.matmul(delta_tilde.t(), spikes_prev_step[i])
                d_b_h_list[i] = delta_tilde.sum(dim=0)

                self.cola_rule.update_loop_gain_standard(
                    state,
                    feedback,
                    sg,
                    prev_feedback[i],
                    prev_sg[i],
                    weights=active,
                )

                prev_delta[i] = delta_tilde.detach()
                prev_feedback[i] = feedback.detach()
                prev_sg[i] = sg.detach()

                if i > 0:
                    feedback = torch.matmul(delta_tilde, self.W_in[i])

            grads: list[torch.Tensor] = []
            grads.extend(d_w_in_list)
            grads.extend(d_w_rec_list)
            grads.extend(d_b_h_list)
            grads.extend([d_w_out, d_b_out])
            _clip_tensor_grads(grads, self.max_grad_norm)

            with torch.no_grad():
                for i in range(len(self.hidden_layers)):
                    self._rmsprop_step(self.rms_state["W_in"][i], self.W_in[i], d_w_in_list[i], step_eta)  # type: ignore[index]
                    self._rmsprop_step(self.rms_state["W_rec"][i], self.W_rec[i], d_w_rec_list[i], step_eta)  # type: ignore[index]
                    self._rmsprop_step(self.rms_state["b_h"][i], self.b_h[i], d_b_h_list[i], step_eta)  # type: ignore[index]
                self._rmsprop_step(self.rms_state["W_out"], self.W_out, d_w_out, step_eta)
                self._rmsprop_step(self.rms_state["b_out"], self.b_out, d_b_out, step_eta)

        frame_acc = total_correct / float(token_norm.item())
        return total_loss, frame_acc

    def train_epoch(self, loader: DataLoader) -> tuple[float, float]:
        total_loss = 0.0
        total_correct = 0.0
        total_tokens = 0.0
        for features_cpu, labels_cpu, mask_cpu in loader:
            features = features_cpu.to(self.device, non_blocking=True)
            labels = labels_cpu.to(self.device, non_blocking=True)
            mask = mask_cpu.to(self.device, non_blocking=True)
            loss, frame_acc = self.train_batch(features, labels, mask)
            tokens = float(mask.sum().item())
            total_loss += loss * tokens
            total_correct += frame_acc * tokens
            total_tokens += tokens
        if total_tokens <= 0.0:
            return 0.0, 1.0
        avg_loss = total_loss / total_tokens
        frame_per = 1.0 - (total_correct / total_tokens)
        return avg_loss, frame_per

    @torch.no_grad()
    def evaluate_loader(self, loader: DataLoader) -> tuple[float, float]:
        total_loss = 0.0
        total_tokens = 0.0
        total_correct = 0.0
        for features_cpu, labels_cpu, mask_cpu in loader:
            features = features_cpu.to(self.device, non_blocking=True)
            labels = labels_cpu.to(self.device, non_blocking=True)
            mask = mask_cpu.to(self.device, non_blocking=True)
            logits_seq = self.forward_logits_sequence(features, mask)
            loss = _sequence_token_ce_loss(logits_seq, labels, mask)
            preds = torch.argmax(logits_seq, dim=-1)
            correct = ((preds == labels).to(mask.dtype) * mask).sum()
            tokens = mask.sum().clamp_min(1.0)
            total_loss += float(loss.item()) * float(tokens.item())
            total_tokens += float(tokens.item())
            total_correct += float(correct.item())
        if total_tokens <= 0.0:
            return 0.0, 1.0
        avg_loss = total_loss / total_tokens
        frame_per = 1.0 - (total_correct / total_tokens)
        return avg_loss, frame_per


class BPTTLIFRecognizer(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_layers: Sequence[int] | int,
        output_size: int,
        recurrent: bool = True,
        beta_mem: float = 0.95,
        v_th: float = 1.0,
        unit_type: str = "snu",
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_layers = parse_hidden_layers(hidden_layers)
        self.output_size = int(output_size)
        self.recurrent = bool(recurrent)
        self.beta_mem = float(beta_mem)
        self.v_th = float(v_th)
        self.unit_type = str(unit_type).lower()
        if self.unit_type not in {"snu", "ssnu"}:
            raise ValueError(f"Unsupported unit_type={unit_type!r}; expected 'snu' or 'ssnu'.")

        self.w_in = nn.ParameterList()
        self.w_rec = nn.ParameterList()
        self.b_h = nn.ParameterList()

        prev_dim = self.input_size
        for h in self.hidden_layers:
            w_in = nn.Parameter(torch.empty(h, prev_dim))
            w_rec = nn.Parameter(torch.empty(h, h))
            b_h = nn.Parameter(torch.zeros(h))
            nn.init.normal_(w_in, mean=0.0, std=1.0 / math.sqrt(max(1, prev_dim)))
            nn.init.normal_(w_rec, mean=0.0, std=1.0 / math.sqrt(max(1, h)))
            self.w_in.append(w_in)
            self.w_rec.append(w_rec)
            self.b_h.append(b_h)
            prev_dim = h

        self.w_out = nn.Parameter(torch.empty(self.output_size, prev_dim))
        self.b_out = nn.Parameter(torch.zeros(self.output_size))
        nn.init.normal_(self.w_out, mean=0.0, std=1.0 / math.sqrt(max(1, prev_dim)))

    def initialize_weights_with_gain(self, gain: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            for h, w_rec in zip(self.hidden_layers, self.w_rec):
                std = float(gain) / math.sqrt(max(1, h))
                rec = rng.standard_normal((h, h), dtype=np.float32) * std
                w_rec.copy_(torch.from_numpy(rec).to(w_rec.device))

    def load_from_manual_params(self, params: Dict[str, Any]) -> None:
        with torch.no_grad():
            for dst, src in zip(self.w_in, params["W_in"]):
                dst.copy_(src.to(dst.device))
            for dst, src in zip(self.w_rec, params["W_rec"]):
                dst.copy_(src.to(dst.device))
            for dst, src in zip(self.b_h, params["b_h"]):
                dst.copy_(src.to(dst.device))
            self.w_out.copy_(params["W_out"].to(self.w_out.device))
            self.b_out.copy_(params["b_out"].to(self.b_out.device))

    def forward_logits_sequence(self, features_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, _ = features_seq.shape
        v = [torch.zeros(batch_size, h, device=features_seq.device) for h in self.hidden_layers]
        spikes_prev = [torch.zeros(batch_size, h, device=features_seq.device) for h in self.hidden_layers]
        logits_steps = []
        for t in range(time_steps):
            active = mask[:, t].view(-1, 1)
            x_t = features_seq[:, t, :] * active
            for i, _ in enumerate(self.hidden_layers):
                i_t = F.linear(x_t, self.w_in[i], self.b_h[i])
                if self.recurrent:
                    i_t = i_t + F.linear(spikes_prev[i], self.w_rec[i], None)
                v_t = self.beta_mem * v[i] * (1.0 - spikes_prev[i]) + i_t
                if self.unit_type == "ssnu":
                    spikes_t = torch.sigmoid(v_t - self.v_th) * active
                else:
                    spikes_t = _SurrogateSpikeFn.apply(v_t - self.v_th) * active
                v[i] = v_t
                spikes_prev[i] = spikes_t
                x_t = spikes_t
            logits_t = F.linear(x_t, self.w_out, self.b_out)
            logits_steps.append(logits_t)
        return torch.stack(logits_steps, dim=1)


class BPTTLSTMRecognizer(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_layers: Sequence[int] | int,
        output_size: int,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_layers = parse_hidden_layers(hidden_layers)
        self.output_size = int(output_size)
        self.bidirectional = bool(bidirectional)

        if len(set(self.hidden_layers)) != 1:
            raise ValueError(
                "LSTM recognizer requires identical hidden size across layers. "
                f"Got hidden_layers={self.hidden_layers}."
            )
        self.hidden_size = int(self.hidden_layers[0])
        self.num_layers = int(len(self.hidden_layers))

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
        )
        out_dim = self.hidden_size * (2 if self.bidirectional else 1)
        self.readout = nn.Linear(out_dim, self.output_size)

    def initialize_weights_with_gain(self, gain: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        std = float(gain) / math.sqrt(max(1, self.hidden_size))
        with torch.no_grad():
            for name, param in self.lstm.named_parameters():
                if "weight_hh" in name:
                    rec = rng.standard_normal(param.shape, dtype=np.float32) * std
                    param.copy_(torch.from_numpy(rec).to(param.device))

    def forward_logits_sequence(self, features_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(dim=1).to(dtype=torch.long).clamp_min(1).cpu()
        packed = pack_padded_sequence(
            features_seq,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        out_seq, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=int(features_seq.shape[1]),
        )
        return self.readout(out_seq)


def _train_bptt_rec_epoch(
    model: BPTTLIFRecognizer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0.0
    total_tokens = 0.0
    for features_cpu, labels_cpu, mask_cpu in loader:
        features = features_cpu.to(device, non_blocking=True)
        labels = labels_cpu.to(device, non_blocking=True)
        mask = mask_cpu.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits_seq = model.forward_logits_sequence(features, mask)
        loss = _sequence_token_ce_loss(logits_seq, labels, mask)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        preds = torch.argmax(logits_seq.detach(), dim=-1)
        correct = ((preds == labels).to(mask.dtype) * mask).sum()
        tokens = mask.sum().clamp_min(1.0)
        total_loss += float(loss.item()) * float(tokens.item())
        total_correct += float(correct.item())
        total_tokens += float(tokens.item())
    if total_tokens <= 0.0:
        return 0.0, 1.0
    avg_loss = total_loss / total_tokens
    frame_per = 1.0 - (total_correct / total_tokens)
    return avg_loss, frame_per


@torch.no_grad()
def _evaluate_bptt_rec(
    model: BPTTLIFRecognizer,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_tokens = 0.0
    for features_cpu, labels_cpu, mask_cpu in loader:
        features = features_cpu.to(device, non_blocking=True)
        labels = labels_cpu.to(device, non_blocking=True)
        mask = mask_cpu.to(device, non_blocking=True)
        logits_seq = model.forward_logits_sequence(features, mask)
        loss = _sequence_token_ce_loss(logits_seq, labels, mask)
        preds = torch.argmax(logits_seq, dim=-1)
        correct = ((preds == labels).to(mask.dtype) * mask).sum()
        tokens = mask.sum().clamp_min(1.0)
        total_loss += float(loss.item()) * float(tokens.item())
        total_correct += float(correct.item())
        total_tokens += float(tokens.item())
    if total_tokens <= 0.0:
        return 0.0, 1.0
    avg_loss = total_loss / total_tokens
    frame_per = 1.0 - (total_correct / total_tokens)
    return avg_loss, frame_per


def scan_gains_recognition(
    gains: np.ndarray,
    build_model,
    train_features: Sequence[np.ndarray],
    train_labels: Sequence[np.ndarray],
    val_features: Sequence[np.ndarray],
    val_labels: Sequence[np.ndarray],
    batch_size: int,
    scan_epochs: int,
    seed: int,
    scan_limit: int = 0,
    max_steps: int = 0,
) -> tuple[float, Dict[str, Any], Dict[str, float]]:
    rng = np.random.default_rng(seed)
    if 0 < scan_limit < len(train_features):
        idx = rng.permutation(len(train_features))[: int(scan_limit)]
        train_features = [train_features[i] for i in idx]
        train_labels = [train_labels[i] for i in idx]

    # Keep a fixed utterance order across gains so the scan compares only the gain.
    perm = rng.permutation(len(train_features))
    train_features = [train_features[i] for i in perm]
    train_labels = [train_labels[i] for i in perm]

    train_loader = _build_sequence_loader(
        train_features, train_labels, batch_size=batch_size, shuffle=False, max_steps=max_steps
    )
    val_loader = _build_sequence_loader(
        val_features, val_labels, batch_size=batch_size, shuffle=False, max_steps=max_steps
    )

    best_gain = float(np.asarray(gains).ravel()[0])
    best_params: Dict[str, Any] | None = None
    best_val_per = float("inf")
    best_val_loss = float("inf")
    base_params = build_model().clone_params()

    gains_arr = np.asarray(gains).ravel()
    total_gains = int(gains_arr.size)
    for gain_idx, gain in enumerate(gains_arr, start=1):
        print(
            f"[scan] ({gain_idx}/{total_gains}) start gain={float(gain):.4f}",
            flush=True,
        )
        init_model: COLALIFRecognizer = build_model()
        init_model.load_params(base_params)
        init_model.initialize_weights_with_gain(float(gain), seed=seed)
        init_params = init_model.clone_params()

        model: COLALIFRecognizer = build_model()
        model.load_params(init_params)
        model.reset_learning_state()
        for scan_epoch in range(1, max(1, int(scan_epochs)) + 1):
            scan_train_loss, scan_train_per = model.train_epoch(train_loader)
            print(
                f"[scan] gain={float(gain):.4f} epoch={scan_epoch}/{max(1, int(scan_epochs))} "
                f"| train_loss={scan_train_loss:.4f} train_per={scan_train_per:.4f}",
                flush=True,
            )
        val_loss, val_per = model.evaluate_loader(val_loader)
        print(
            f"[scan] gain={float(gain):.4f} | val_per={val_per:.4f} | val_loss={val_loss:.4f}",
            flush=True,
        )

        better = val_per < best_val_per - 1e-8 or (abs(val_per - best_val_per) <= 1e-8 and val_loss < best_val_loss)
        if better:
            best_gain = float(gain)
            best_val_per = float(val_per)
            best_val_loss = float(val_loss)
            best_params = init_params

    if best_params is None:
        raise RuntimeError("Gain scan failed to produce a best model for TIMIT.")
    return best_gain, best_params, {"val_per": best_val_per, "val_loss": best_val_loss}


def scan_gains_lstm_recognition(
    gains: np.ndarray,
    build_model,
    train_features: Sequence[np.ndarray],
    train_labels: Sequence[np.ndarray],
    val_features: Sequence[np.ndarray],
    val_labels: Sequence[np.ndarray],
    batch_size: int,
    scan_epochs: int,
    seed: int,
    lr: float,
    rms_decay: float,
    rms_eps: float,
    scan_limit: int = 0,
    max_steps: int = 0,
    max_grad_norm: float = 5.0,
) -> tuple[float, Dict[str, torch.Tensor], Dict[str, float]]:
    rng = np.random.default_rng(seed)
    if 0 < scan_limit < len(train_features):
        idx = rng.permutation(len(train_features))[: int(scan_limit)]
        train_features = [train_features[i] for i in idx]
        train_labels = [train_labels[i] for i in idx]

    # Keep a fixed utterance order across gains so the scan compares only the gain.
    perm = rng.permutation(len(train_features))
    train_features = [train_features[i] for i in perm]
    train_labels = [train_labels[i] for i in perm]

    train_loader = _build_sequence_loader(
        train_features, train_labels, batch_size=batch_size, shuffle=False, max_steps=max_steps
    )
    val_loader = _build_sequence_loader(
        val_features, val_labels, batch_size=batch_size, shuffle=False, max_steps=max_steps
    )

    def _clone_state(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    best_gain = float(np.asarray(gains).ravel()[0])
    best_state: Dict[str, torch.Tensor] | None = None
    best_val_per = float("inf")
    best_val_loss = float("inf")

    base_model: BPTTLSTMRecognizer = build_model().to(DEFAULT_DEVICE)
    base_state = _clone_state(base_model.state_dict())

    gains_arr = np.asarray(gains).ravel()
    total_gains = int(gains_arr.size)
    for gain_idx, gain in enumerate(gains_arr, start=1):
        print(
            f"[scan] ({gain_idx}/{total_gains}) start gain={float(gain):.4f}",
            flush=True,
        )

        init_model: BPTTLSTMRecognizer = build_model().to(DEFAULT_DEVICE)
        init_model.load_state_dict({k: v.to(DEFAULT_DEVICE) for k, v in base_state.items()})
        init_model.initialize_weights_with_gain(float(gain), seed=seed)
        init_state = _clone_state(init_model.state_dict())

        model: BPTTLSTMRecognizer = build_model().to(DEFAULT_DEVICE)
        model.load_state_dict({k: v.to(DEFAULT_DEVICE) for k, v in init_state.items()})
        optimizer = torch.optim.RMSprop(
            model.parameters(),
            lr=float(lr),
            alpha=float(rms_decay),
            eps=float(rms_eps),
        )
        for scan_epoch in range(1, max(1, int(scan_epochs)) + 1):
            scan_train_loss, scan_train_per = _train_bptt_rec_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                max_grad_norm=float(max_grad_norm),
                device=DEFAULT_DEVICE,
            )
            print(
                f"[scan] gain={float(gain):.4f} epoch={scan_epoch}/{max(1, int(scan_epochs))} "
                f"| train_loss={scan_train_loss:.4f} train_per={scan_train_per:.4f}",
                flush=True,
            )
        val_loss, val_per = _evaluate_bptt_rec(
            model=model,
            loader=val_loader,
            device=DEFAULT_DEVICE,
        )
        print(
            f"[scan] gain={float(gain):.4f} | val_per={val_per:.4f} | val_loss={val_loss:.4f}",
            flush=True,
        )

        better = val_per < best_val_per - 1e-8 or (abs(val_per - best_val_per) <= 1e-8 and val_loss < best_val_loss)
        if better:
            best_gain = float(gain)
            best_val_per = float(val_per)
            best_val_loss = float(val_loss)
            best_state = init_state

    if best_state is None:
        raise RuntimeError("Gain scan failed to produce a best LSTM model for TIMIT.")
    return best_gain, best_state, {"val_per": best_val_per, "val_loss": best_val_loss}


def _write_timit_artifacts(
    output_dir: Path,
    run_config: Dict[str, Any],
    scan_result: Dict[str, Any],
    results: Dict[str, Dict[str, Any]],
    history: Dict[str, list[Dict[str, Any]]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    (output_dir / "scan.json").write_text(json.dumps(scan_result, indent=2), encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = ["model,epoch,train_loss,train_per,val_loss,val_per"]
    for model_name, rows in history.items():
        for row in rows:
            lines.append(
                f"{model_name},{row['epoch']},{row['train_loss']:.8f},{row['train_per']:.8f},"
                f"{row['val_loss']:.8f},{row['val_per']:.8f}"
            )
    (output_dir / "history.csv").write_text("\n".join(lines), encoding="utf-8")


def run_timit_task(task_data: Dict[str, Any], args: argparse.Namespace, gains: np.ndarray) -> None:
    set_global_seed(int(getattr(args, "seed", 0)))

    train_features = task_data["train_features"]
    train_labels = task_data["train_labels"]
    dev_features = task_data["dev_features"]
    dev_labels = task_data["dev_labels"]
    test_features = task_data["test_features"]
    test_labels = task_data["test_labels"]
    input_size = int(task_data.get("input_size", getattr(args, "input_size", 39)))
    output_size = int(task_data.get("output_size", 39))
    hidden_layers = parse_hidden_layers(
        getattr(args, "hidden_layers", None),
        fallback=int(getattr(args, "hidden", 200)),
    )
    recurrent = bool(getattr(args, "recurrent", True))
    unit_type_arg = str(getattr(args, "unit_type", "snu")).lower()
    if unit_type_arg not in {"snu", "ssnu"}:
        raise ValueError(f"Unsupported unit_type={unit_type_arg!r}; expected 'snu' or 'ssnu'.")
    requested_arch = str(getattr(args, "architecture", "auto")).lower()
    if requested_arch not in {"auto", "ssnu", "snu", "lstm"}:
        raise ValueError(f"Unsupported architecture={requested_arch!r}.")
    if requested_arch == "lstm":
        architecture = "lstm"
        unit_type = "lstm"
        recurrent = True
    elif requested_arch == "ssnu":
        architecture = "ssnu"
        unit_type = "ssnu"
        recurrent = True
    elif requested_arch == "snu":
        architecture = "snu"
        unit_type = "snu"
        recurrent = False
    else:
        unit_type = unit_type_arg
        if unit_type == "ssnu" and recurrent:
            architecture = "ssnu"
        elif unit_type == "snu" and not recurrent:
            architecture = "snu"
        else:
            architecture = "custom-snn"

    max_steps = int(getattr(args, "max_steps", 0))
    print(
        "[config] task=timit | train={} dev={} test={} | architecture={} | hidden_layers={} | "
        "unit_type={} | recurrent={} | epochs={} scan_epochs={} batch={} lr={} feature={} max_steps={}".format(
            len(train_features),
            len(dev_features),
            len(test_features),
            architecture,
            hidden_layers,
            unit_type,
            recurrent,
            int(getattr(args, "epochs", 24)),
            int(getattr(args, "scan_epochs", 2)),
            int(getattr(args, "batch_size", 32)),
            float(getattr(args, "lr", 8e-3)),
            str(getattr(args, "feature_type", "htk")),
            max_steps,
        ),
        flush=True,
    )
    run_config: Dict[str, Any] = {
        "task_id": getattr(args, "task", None),
        "task_name": str(task_data.get("task_name", "TIMIT Framewise Recognition")),
        "task_type": "snn_recognition",
        "seed": int(getattr(args, "seed", 0)),
        "device": str(DEFAULT_DEVICE),
        "epochs": int(getattr(args, "epochs", 24)),
        "scan_epochs": int(getattr(args, "scan_epochs", 2)),
        "batch_size": int(getattr(args, "batch_size", 32)),
        "hidden_layers": [int(h) for h in hidden_layers],
        "architecture": architecture,
        "unit_type": unit_type,
        "recurrent": bool(recurrent),
        "input_size": int(input_size),
        "output_size": int(output_size),
        "feature_type": str(getattr(args, "feature_type", "htk")),
        "lr": float(getattr(args, "lr", 8e-3)),
        "optimizer": "RMSProp",
        "rms_decay": float(getattr(args, "rms_decay", 0.95)),
        "rms_eps": float(getattr(args, "rms_eps", 1e-8)),
        "max_steps": int(max_steps),
        "train_utterances": int(len(train_features)),
        "dev_utterances": int(len(dev_features)),
        "test_utterances": int(len(test_features)),
        "scan_limit": int(getattr(args, "scan_limit", 0)),
        "no_bptt": bool(getattr(args, "no_bptt", False)),
        "log_every": int(getattr(args, "log_every", 1)),
        "gains": [float(x) for x in np.asarray(gains).ravel().tolist()],
        "paper_alignment": {
            "input_neurons": 39,
            "hidden_layers": "1/2/3 supported",
            "hidden_units": 200,
            "output_units": 39,
            "architectures": ["lstm", "ssnu (recurrent)", "snu (feed-forward)"],
            "recommended_feature_type": "htk",
            "optimizer": "RMSProp",
            "rms_decay": 0.95,
            "rms_eps": 1e-8,
            "epochs": 24,
            "ostl_lr_search_range": [1e-5, 1e-2],
            "ostl_reported_snu_lr": 8e-3,
        },
    }

    def build_cola() -> COLALIFRecognizer:
        return COLALIFRecognizer(
            input_size=input_size,
            hidden_layers=hidden_layers,
            output_size=output_size,
            eta=float(args.lr),
            device=DEFAULT_DEVICE,
            recurrent=recurrent,
            rms_decay=float(args.rms_decay),
            rms_eps=float(args.rms_eps),
            max_grad_norm=5.0,
            unit_type=unit_type,
        )

    def build_lstm() -> BPTTLSTMRecognizer:
        return BPTTLSTMRecognizer(
            input_size=input_size,
            hidden_layers=hidden_layers,
            output_size=output_size,
        )

    scan_limit = int(getattr(args, "scan_limit", 0))
    if architecture == "lstm":
        best_gain, init_params, scan_stats = scan_gains_lstm_recognition(
            gains=np.asarray(gains, dtype=np.float32),
            build_model=build_lstm,
            train_features=train_features,
            train_labels=train_labels,
            val_features=dev_features,
            val_labels=dev_labels,
            batch_size=int(args.batch_size),
            scan_epochs=int(args.scan_epochs),
            seed=int(args.seed),
            lr=float(args.lr),
            rms_decay=float(args.rms_decay),
            rms_eps=float(args.rms_eps),
            scan_limit=scan_limit,
            max_steps=max_steps,
            max_grad_norm=5.0,
        )
    else:
        best_gain, init_params, scan_stats = scan_gains_recognition(
            gains=np.asarray(gains, dtype=np.float32),
            build_model=build_cola,
            train_features=train_features,
            train_labels=train_labels,
            val_features=dev_features,
            val_labels=dev_labels,
            batch_size=int(args.batch_size),
            scan_epochs=int(args.scan_epochs),
            seed=int(args.seed),
            scan_limit=scan_limit,
            max_steps=max_steps,
        )
    print(
        f"[scan] best_gain={best_gain:.4f} | val_per={scan_stats['val_per']:.4f} "
        f"| val_loss={scan_stats['val_loss']:.4f}",
        flush=True,
    )

    train_loader = _build_sequence_loader(
        train_features, train_labels, batch_size=int(args.batch_size), shuffle=True, max_steps=max_steps
    )
    val_loader = _build_sequence_loader(
        dev_features, dev_labels, batch_size=int(args.batch_size), shuffle=False, max_steps=max_steps
    )
    test_loader = _build_sequence_loader(
        test_features, test_labels, batch_size=int(args.batch_size), shuffle=False, max_steps=max_steps
    )

    models: Dict[str, Any] = {}
    if architecture == "lstm":
        if bool(getattr(args, "no_bptt", False)):
            print("[warn] --no-bptt is ignored for architecture=lstm.", flush=True)
        models["BPTT-LSTM"] = build_lstm().to(DEFAULT_DEVICE)
    else:
        models["COLA-SNN"] = build_cola()
        if not bool(getattr(args, "no_bptt", False)):
            models["BPTT-SNN"] = BPTTLIFRecognizer(
                input_size=input_size,
                hidden_layers=hidden_layers,
                output_size=output_size,
                recurrent=recurrent,
                unit_type=unit_type,
            ).to(DEFAULT_DEVICE)

    results: Dict[str, Dict[str, Any]] = {}
    history: Dict[str, list[Dict[str, Any]]] = {}
    log_every_cfg = int(getattr(args, "log_every", 1))
    if log_every_cfg <= 0:
        log_every = max(1, int(getattr(args, "epochs", 1)) // 6)
    else:
        log_every = log_every_cfg

    for name, model in models.items():
        print(f"[train] {name}", flush=True)
        best_state = None
        best_epoch = 0
        best_val_per = float("inf")
        best_val_loss = float("inf")
        rows: list[Dict[str, Any]] = []

        if isinstance(model, COLALIFRecognizer):
            model.load_params(init_params)
            model.reset_learning_state()
            for epoch in range(1, int(args.epochs) + 1):
                train_loss, train_per = model.train_epoch(train_loader)
                val_loss, val_per = model.evaluate_loader(val_loader)
                rows.append(
                    {
                        "epoch": epoch,
                        "train_loss": float(train_loss),
                        "train_per": float(train_per),
                        "val_loss": float(val_loss),
                        "val_per": float(val_per),
                    }
                )
                better = val_per < best_val_per - 1e-8 or (
                    abs(val_per - best_val_per) <= 1e-8 and val_loss < best_val_loss
                )
                if better:
                    best_val_per = float(val_per)
                    best_val_loss = float(val_loss)
                    best_epoch = epoch
                    best_state = model.clone_params()
                if epoch == 1 or epoch == int(args.epochs) or epoch % log_every == 0:
                    print(
                        f"  epoch {epoch:03d} | train_loss={train_loss:.4f} train_per={train_per:.4f} "
                        f"| val_loss={val_loss:.4f} val_per={val_per:.4f}",
                        flush=True,
                    )
            if best_state is not None:
                model.load_params(best_state)
            test_loss, test_per = model.evaluate_loader(test_loader)
        else:
            assert isinstance(model, (BPTTLIFRecognizer, BPTTLSTMRecognizer))
            if isinstance(model, BPTTLIFRecognizer):
                model.load_from_manual_params(init_params)
            else:
                model.load_state_dict({k: v.to(DEFAULT_DEVICE) for k, v in init_params.items()})
            optimizer = torch.optim.RMSprop(
                model.parameters(),
                lr=float(args.lr),
                alpha=float(args.rms_decay),
                eps=float(args.rms_eps),
            )
            for epoch in range(1, int(args.epochs) + 1):
                train_loss, train_per = _train_bptt_rec_epoch(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    max_grad_norm=5.0,
                    device=DEFAULT_DEVICE,
                )
                val_loss, val_per = _evaluate_bptt_rec(
                    model=model,
                    loader=val_loader,
                    device=DEFAULT_DEVICE,
                )
                rows.append(
                    {
                        "epoch": epoch,
                        "train_loss": float(train_loss),
                        "train_per": float(train_per),
                        "val_loss": float(val_loss),
                        "val_per": float(val_per),
                    }
                )
                better = val_per < best_val_per - 1e-8 or (
                    abs(val_per - best_val_per) <= 1e-8 and val_loss < best_val_loss
                )
                if better:
                    best_val_per = float(val_per)
                    best_val_loss = float(val_loss)
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch == 1 or epoch == int(args.epochs) or epoch % log_every == 0:
                    print(
                        f"  epoch {epoch:03d} | train_loss={train_loss:.4f} train_per={train_per:.4f} "
                        f"| val_loss={val_loss:.4f} val_per={val_per:.4f}",
                        flush=True,
                    )
            if best_state is not None:
                model.load_state_dict({k: v.to(DEFAULT_DEVICE) for k, v in best_state.items()})
            test_loss, test_per = _evaluate_bptt_rec(model=model, loader=test_loader, device=DEFAULT_DEVICE)

        results[name] = {
            "best_epoch": int(best_epoch),
            "best_val_per": float(best_val_per),
            "best_val_loss": float(best_val_loss),
            "test_per": float(test_per),
            "test_loss": float(test_loss),
        }
        history[name] = rows
        print(
            f"[done] {name} | best_val_per={results[name]['best_val_per']:.4f} "
            f"| test_per={results[name]['test_per']:.4f}",
            flush=True,
        )

    if bool(getattr(args, "plot", True)):
        plot_path = getattr(args, "plot_path", None)
        if plot_path:
            output_dir = Path(plot_path)
        else:
            task_id = str(getattr(args, "task", "timit"))
            output_dir = PROJECT_ROOT / "plots" / f"snn_{task_id}"
        scan_result = {
            "best_gain": float(best_gain),
            "stats": scan_stats,
            "init_params": _serialize_tensor_dict(init_params),
        }
        _write_timit_artifacts(
            output_dir=output_dir,
            run_config=run_config,
            scan_result=scan_result,
            results=results,
            history=history,
        )
        print(f"[output] saved artifacts to '{output_dir}'.", flush=True)

