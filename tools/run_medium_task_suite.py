"""Launch and track the medium paper-alignment experiment suite."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_ROOT = ROOT / "runs" / "medium_task_suite"
GEN_ROOT = ROOT / "generated_data" / "medium_task_suite"
MNIST_SRC = ROOT / "refs" / "official_repos" / "rnn" / "FPTT-main" / "data" / "MNIST" / "raw"

PYTHON = sys.executable


@dataclass
class TaskSpec:
    name: str
    group: str
    script: Path
    workdir: Path
    args: list[str]
    uses_fallback_data: bool = False
    notes: str = ""


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_tree_contents(src: Path, dst: Path) -> None:
    ensure_dir(dst)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            copy_tree_contents(item, target)
        else:
            if not target.exists():
                shutil.copy2(item, target)


def stage_mnist_raw() -> dict[str, str]:
    if not MNIST_SRC.exists():
        raise FileNotFoundError(f"MNIST raw source not found: {MNIST_SRC}")
    targets = {
        "rnn_classification": ROOT / "Compare_RNN" / "task" / "classification" / "data" / "MNIST" / "raw",
        "cnn_classification": ROOT / "Compare_CNN" / "task" / "classification" / "data" / "MNIST" / "raw",
        "rnn_task_root": ROOT / "Compare_RNN" / "task" / "data" / "MNIST" / "raw",
    }
    for dst in targets.values():
        copy_tree_contents(MNIST_SRC, dst)
    return {k: str(v) for k, v in targets.items()}


def _repeat_words(seed: int, count: int, vocab_size: int) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"tok{i}" for i in range(vocab_size)]
    words: list[str] = []
    for idx in range(count):
        if idx % 23 == 22:
            words.append("<eos>")
        else:
            words.append(rng.choice(vocab))
    return words


def create_ptb_text(root: Path, total_tokens: int = 24000, vocab_size: int = 120) -> Path:
    ensure_dir(root)
    tokens = _repeat_words(seed=1234, count=total_tokens, vocab_size=vocab_size)
    n_train = int(total_tokens * 0.8)
    n_valid = int(total_tokens * 0.1)
    splits = {
        "ptb.train.txt": " ".join(tokens[:n_train]),
        "ptb.valid.txt": " ".join(tokens[n_train : n_train + n_valid]),
        "ptb.test.txt": " ".join(tokens[n_train + n_valid :]),
    }
    for name, text in splits.items():
        (root / name).write_text(text + "\n", encoding="utf-8")
    return root


def create_wikitext_raw(root: Path, total_lines: int = 2400) -> Path:
    ensure_dir(root)
    topics = [
        "science", "history", "music", "vision", "language", "neuron", "system", "dynamics",
        "stability", "sequence", "optimization", "learning",
    ]
    lines = []
    for idx in range(total_lines):
        topic = topics[idx % len(topics)]
        lines.append(
            f"line {idx} discusses {topic} with repeated tokens for medium scale language modeling ."
        )
    n_train = int(total_lines * 0.8)
    n_valid = int(total_lines * 0.1)
    splits = {
        "wiki.train.raw": "\n".join(lines[:n_train]) + "\n",
        "wiki.valid.raw": "\n".join(lines[n_train : n_train + n_valid]) + "\n",
        "wiki.test.raw": "\n".join(lines[n_train + n_valid :]) + "\n",
    }
    for name, text in splits.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


def create_uci_har_npz(path: Path, train_n: int = 256, test_n: int = 128, features: int = 9, steps: int = 128) -> Path:
    ensure_dir(path.parent)
    rng = np.random.default_rng(123)
    num_classes = 6

    def build_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.zeros((n, features, steps), dtype=np.float32)
        y = np.zeros((n,), dtype=np.int64)
        subjects = np.zeros((n,), dtype=np.int64)
        base_t = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        for i in range(n):
            label = i % num_classes
            y[i] = label
            subjects[i] = (i % 20) + 1
            for f in range(features):
                freq = 1.0 + 0.25 * label + 0.05 * f
                phase = 0.2 * label + 0.1 * f
                signal = np.sin(2.0 * np.pi * freq * base_t + phase)
                trend = (label - 2.5) * 0.03 + 0.01 * f
                noise = rng.normal(0.0, 0.03, size=steps).astype(np.float32)
                x[i, f] = signal + trend + noise
        return x, y, subjects

    x_train, y_train, subject_train = build_split(train_n)
    x_test, y_test, subject_test = build_split(test_n)
    np.savez_compressed(
        path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        subject_train=subject_train,
        subject_test=subject_test,
    )
    return path


def create_dvs_cifar_npz(path: Path, train_n: int = 192, test_n: int = 96, time_bins: int = 6, height: int = 16, width: int = 16) -> Path:
    ensure_dir(path.parent)
    rng = np.random.default_rng(321)
    num_classes = 10
    channels = 2

    def build_split(n: int) -> tuple[np.ndarray, np.ndarray]:
        data = np.zeros((n, time_bins, height, width, channels), dtype=np.float32)
        labels = np.zeros((n,), dtype=np.int64)
        yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        for i in range(n):
            label = i % num_classes
            labels[i] = label
            cx = 2 + (label % 5) * 3
            cy = 2 + (label // 5) * 6
            for t in range(time_bins):
                x0 = (cx + t + label) % width
                y0 = (cy + 2 * t + label) % height
                blob = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / 6.0).astype(np.float32)
                data[i, t, :, :, 0] = blob
                data[i, t, :, :, 1] = np.roll(blob, shift=1 + (label % 3), axis=1)
                data[i, t] += rng.normal(0.0, 0.01, size=(height, width, channels)).astype(np.float32)
        return data, labels

    x_train, y_train = build_split(train_n)
    x_test, y_test = build_split(test_n)
    np.savez_compressed(
        path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        time_bins=np.int64(time_bins),
        use_polarity=np.bool_(True),
        spatial_downsample=np.int64(1),
        source=np.array("synthetic_medium", dtype=object),
    )
    return path


def create_timit_processed(root: Path, feature_dim: int = 39) -> Path:
    rng = np.random.default_rng(999)
    ensure_dir(root)
    split_sizes = {
        "train": 96,
        "develop": 32,
        "test": 32,
    }
    for split, utterances in split_sizes.items():
        split_dir = ensure_dir(root / split)
        feats: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        for idx in range(utterances):
            length = 28 + (idx % 24)
            label_id = idx % 39
            base = np.linspace(0.0, 1.0, length, dtype=np.float32)
            feat = np.zeros((length, feature_dim), dtype=np.float32)
            for j in range(feature_dim):
                feat[:, j] = np.sin(base * (0.3 * label_id + 0.05 * j + 1.0)) + 0.01 * j
            feat += rng.normal(0.0, 0.03, size=feat.shape).astype(np.float32)
            lab = np.full((length,), label_id, dtype=np.int64)
            feats.append(feat)
            labels.append(lab)
        for feature_name in ("mfccs.pickle", "filter_banks.pickle", "htk.pickle"):
            with (split_dir / feature_name).open("wb") as f:
                pickle.dump(feats, f)
        with (split_dir / "reduced_phonems.pickle").open("wb") as f:
            pickle.dump(labels, f)
    return root


def prepare_fallback_assets() -> dict[str, str]:
    ensure_dir(GEN_ROOT)
    assets = {
        "mnist_stage": stage_mnist_raw(),
        "ptb_dir": str(create_ptb_text(GEN_ROOT / "ptb_medium")),
        "wikitext_dir": str(create_wikitext_raw(GEN_ROOT / "wikitext2_raw_medium")),
        "uci_har_npz": str(create_uci_har_npz(GEN_ROOT / "uci_har_medium.npz")),
        "dvs_cifar_npz": str(create_dvs_cifar_npz(GEN_ROOT / "dvs_cifar10_medium.npz")),
        "timit_processed": str(create_timit_processed(GEN_ROOT / "timit_processed_medium")),
    }
    return assets


def common_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HOME"] = str(ensure_dir(GEN_ROOT / ".hf_home"))
    env["HF_DATASETS_CACHE"] = str(ensure_dir(GEN_ROOT / ".hf_datasets"))
    env["TRANSFORMERS_CACHE"] = str(ensure_dir(GEN_ROOT / ".hf_transformers"))
    env["KERAS_HOME"] = str(ensure_dir(GEN_ROOT / ".keras"))
    return env


def _safe_token(text: str) -> str:
    out = []
    for ch in text.strip().lower():
        out.append(ch if ch.isalnum() else "_")
    token = "".join(out)
    while "__" in token:
        token = token.replace("__", "_")
    return token.strip("_") or "all"


def build_tasks(assets: dict[str, str], runs_root: Path) -> list[TaskSpec]:
    rnn_cls = ROOT / "Compare_RNN" / "task" / "classification"
    rnn_reg = ROOT / "Compare_RNN" / "task" / "regression"
    rnn_lm = ROOT / "Compare_RNN" / "task" / "lm"
    cnn_cls = ROOT / "Compare_CNN" / "task" / "classification"
    cnn_reg = ROOT / "Compare_CNN" / "task" / "regression"
    snn_cls = ROOT / "Compare_SNN" / "task" / "classification"

    tasks: list[TaskSpec] = []

    def add(name: str, group: str, script: Path, workdir: Path, args: list[str], *, fallback: bool = False, notes: str = "") -> None:
        tasks.append(TaskSpec(name=name, group=group, script=script, workdir=workdir, args=args, uses_fallback_data=fallback, notes=notes))

    rnn_cls_common = ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "8", "--hidden", "64", "--lr", "1e-3", "--train-limit", "192", "--test-limit", "96", "--gains", "0.8,1.0", "--no-plot", "--no-eprop"]
    add("rnn_row_mnist", "rnn_classification", rnn_cls / "row_mnist.py", rnn_cls, rnn_cls_common)
    add("rnn_pixel_mnist", "rnn_classification", rnn_cls / "pixel_mnist.py", rnn_cls, rnn_cls_common)
    add("rnn_pixelmnist", "rnn_classification", rnn_cls / "pixelmnist.py", rnn_cls, rnn_cls_common)
    add("rnn_permute_mnist", "rnn_classification", rnn_cls / "permute_mnist.py", rnn_cls, rnn_cls_common)
    add("rnn_row_cifar10", "rnn_classification", rnn_cls / "row_cifar10.py", rnn_cls, rnn_cls_common)
    add("rnn_seq_cifar10", "rnn_classification", rnn_cls / "seq_cifar10.py", rnn_cls, rnn_cls_common)
    add(
        "rnn_pixelcifar10",
        "rnn_classification",
        rnn_cls / "pixelcifar10.py",
        rnn_cls,
        ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "1", "--hidden", "16", "--lr", "1e-3", "--train-limit", "64", "--test-limit", "32", "--gains", "1.0", "--no-plot", "--no-eprop"],
    )
    add("rnn_shd", "rnn_classification", rnn_cls / "shd.py", rnn_cls, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "8", "--hidden", "64", "--train-limit", "128", "--test-limit", "64", "--gains", "0.8,1.0", "--no-plot", "--no-eprop"])
    add("rnn_uci_har", "rnn_classification", rnn_cls / "uci_har.py", rnn_cls, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "8", "--hidden", "64", "--train-limit", "192", "--test-limit", "96", "--gains", "0.8,1.0", "--har-npz", assets["uci_har_npz"], "--no-plot", "--no-eprop"], fallback=True, notes="synthetic UCI HAR fallback")
    add("rnn_dvs_cifar10", "rnn_classification", rnn_cls / "dvs_cifar10.py", rnn_cls, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "4", "--hidden", "64", "--train-limit", "128", "--test-limit", "64", "--dvs-npz", assets["dvs_cifar_npz"], "--dvs-time-bins", "6", "--gains", "0.8,1.0", "--no-plot", "--no-eprop"], fallback=True, notes="synthetic DVS-CIFAR10 fallback")
    add("rnn_fptt_only_mnist", "rnn_classification", rnn_cls / "fptt_only_mnist.py", rnn_cls, ["--epochs", "1", "--batch-size", "8", "--hidden", "64", "--train-limit", "192", "--test-limit", "96", "--gain", "1.0", "--no-plot"])
    add("rnn_row_mnist_bptt_only", "rnn_classification", rnn_cls / "row_mnist_bptt_only.py", rnn_cls, ["--epochs", "1", "--batch-size", "8", "--hidden", "64", "--train-limit", "192", "--test-limit", "96", "--gain", "1.0", "--no-plot"])

    rnn_reg_common = ["--epochs", "2", "--scan-epochs", "1", "--batch-size", "16", "--hidden", "64", "--train-samples", "256", "--test-samples", "64", "--gains", "0.8,1.0", "--no-plot", "--no-eprop"]
    add("rnn_adding_task", "rnn_regression", rnn_reg / "adding_task.py", rnn_reg, rnn_reg_common + ["--seq-len", "48"])
    add("rnn_lorenz_attractor", "rnn_regression", rnn_reg / "lorenz_attractor.py", rnn_reg, rnn_reg_common + ["--seq-len", "48"])
    add("rnn_lorenz_attractor_localrule", "rnn_regression", rnn_reg / "lorenz_attractor_localrule.py", rnn_reg, ["--epochs", "2", "--batch-size", "16", "--hidden", "64", "--lr", "1e-3", "--train-samples", "256", "--test-samples", "64", "--seq-len", "48", "--no-plot", "--no-eprop"])
    add("rnn_lorenz_image", "rnn_regression", rnn_reg / "lorenz_image.py", rnn_reg, rnn_reg_common + ["--seq-len", "24", "--frame-h", "16", "--frame-w", "16"])
    add("rnn_movie_clip", "rnn_regression", rnn_reg / "movie_clip.py", rnn_reg, rnn_reg_common + ["--seq-len", "24", "--base-frames", "8", "--frame-h", "12", "--frame-w", "12"])
    add("rnn_movie_prediction", "rnn_regression", rnn_reg / "movie_prediction.py", rnn_reg, rnn_reg_common + ["--seq-len", "24", "--frame-h", "12", "--frame-w", "12"])
    add("rnn_ready_set_go", "rnn_regression", rnn_reg / "ready_set_go.py", rnn_reg, rnn_reg_common + ["--seq-len", "48"])

    add("rnn_ptb_char", "rnn_lm", rnn_lm / "ptb_char.py", rnn_lm, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "16", "--hidden", "64", "--ptb-path", assets["ptb_dir"], "--ptb-block-size", "48", "--ptb-steps-per-epoch", "20", "--ptb-val-steps", "8", "--ptb-max-chars", "8000", "--gains", "0.8,1.0", "--no-plot", "--no-eprop"], fallback=True, notes="synthetic PTB text fallback")
    add("rnn_ptb_word", "rnn_lm", rnn_lm / "ptb_word.py", rnn_lm, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "16", "--hidden", "64", "--dummy", "--dummy-tokens", "12000", "--dummy-vocab", "120", "--ptb-block-size", "32", "--ptb-steps-per-epoch", "20", "--ptb-val-steps", "8", "--gains", "0.8,1.0", "--no-plot", "--no-eprop"], fallback=True, notes="script-supported dummy PTB")
    add("rnn_wikitext2_char", "rnn_lm", rnn_lm / "wikitext2_char.py", rnn_lm, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "16", "--hidden", "64", "--wikitext-path", assets["wikitext_dir"], "--ptb-block-size", "48", "--ptb-steps-per-epoch", "20", "--ptb-val-steps", "8", "--ptb-max-chars", "8000", "--gains", "0.8,1.0", "--no-plot", "--no-eprop"], fallback=True, notes="synthetic WikiText-2 raw fallback")

    cnn_cls_common = ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "8", "--hidden", "64", "--enc-channels", "8,16", "--steps", "4", "--train-limit", "192", "--test-limit", "96", "--gains", "0.5,1.0", "--no-plot", "--no-eprop"]
    add("cnn_fashion_mnist", "cnn_classification", cnn_cls / "fashion_mnist.py", cnn_cls, cnn_cls_common)
    add("cnn_permute_mnist", "cnn_classification", cnn_cls / "permute_mnist.py", cnn_cls, cnn_cls_common)
    add("cnn_pixel_mnist", "cnn_classification", cnn_cls / "pixel_mnist.py", cnn_cls, cnn_cls_common)
    add("cnn_row_mnist", "cnn_classification", cnn_cls / "row_mnist.py", cnn_cls, cnn_cls_common)
    add("cnn_seq_cifar10", "cnn_classification", cnn_cls / "seq_cifar10.py", cnn_cls, cnn_cls_common)
    add("cnn_dvs_gesture", "cnn_classification", cnn_cls / "dvs_gesture.py", cnn_cls, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "4", "--hidden", "64", "--enc-channels", "8,16", "--steps", "4", "--train-limit", "64", "--test-limit", "32", "--gains", "0.5,1.0", "--no-plot", "--no-eprop"])
    add("cnn_dvs_cifar10", "cnn_classification", cnn_cls / "dvs_cifar10.py", cnn_cls, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "4", "--hidden", "64", "--enc-channels", "8,16", "--steps", "4", "--train-limit", "128", "--test-limit", "64", "--dvs-npz", assets["dvs_cifar_npz"], "--dvs-time-bins", "6", "--gains", "0.5,1.0", "--no-plot", "--no-eprop"], fallback=True, notes="synthetic DVS-CIFAR10 fallback")
    add("cnn_fptt_only_mnist", "cnn_classification", cnn_cls / "fptt_only_mnist.py", cnn_cls, ["--epochs", "1", "--batch-size", "8", "--hidden", "64", "--enc-channels", "8,16", "--steps", "4", "--train-limit", "192", "--test-limit", "96", "--gain", "1.0", "--no-plot"])

    add("cnn_movie_clip", "cnn_regression", cnn_reg / "movie_clip.py", cnn_reg, ["--epochs", "2", "--scan-epochs", "1", "--batch-size", "8", "--hidden", "64", "--train-samples", "192", "--test-samples", "48", "--seq-len", "16", "--base-frames", "8", "--frame-h", "12", "--frame-w", "12", "--gains", "0.5,1.0", "--no-plot", "--no-eprop"])

    add("snn_shd", "snn", snn_cls / "shd.py", snn_cls, ["--preset", "quick", "--epochs", "1", "--scan-epochs", "1", "--batch-size", "8", "--hidden-layers", "32,32", "--nb-layers", "3", "--train-limit", "128", "--test-limit", "64", "--gains", "1.0", "--data-length", "50", "--no-download", "--num-workers", "0", "--output-dir", str(runs_root / "snn_shd"), "--log-every", "1"])
    add("snn_nmnist", "snn", snn_cls / "mnist.py", snn_cls, ["--preset", "quick", "--epochs", "1", "--scan-epochs", "1", "--batch-size", "8", "--hidden-layers", "32,32", "--nb-layers", "3", "--train-limit", "128", "--test-limit", "64", "--gains", "1.0", "--data-length", "7", "--no-download", "--num-workers", "0", "--output-dir", str(runs_root / "snn_nmnist"), "--log-every", "1"])
    add("snn_gesture", "snn", snn_cls / "gesture.py", snn_cls, ["--preset", "quick", "--epochs", "1", "--scan-epochs", "1", "--batch-size", "4", "--hidden-layers", "32,32", "--nb-layers", "3", "--train-limit", "64", "--test-limit", "32", "--gains", "1.0", "--data-length", "12", "--no-download", "--num-workers", "0", "--output-dir", str(runs_root / "snn_gesture"), "--log-every", "1"])
    add("snn_gesture_egru", "snn", snn_cls / "gesture_egru.py", snn_cls, ["--preset", "quick", "--epochs", "1", "--scan-epochs", "1", "--batch-size", "4", "--units", "64", "--num-layers", "1", "--train-limit", "64", "--test-limit", "32", "--gains", "1.0", "--no-download", "--num-workers", "0", "--output-dir", str(runs_root / "snn_gesture_egru"), "--log-every", "1"])
    add("snn_timit", "snn", snn_cls / "timit.py", snn_cls, ["--epochs", "1", "--scan-epochs", "1", "--batch-size", "8", "--hidden-layers", "64", "--feature-type", "mfcc", "--dataset-dir", assets["timit_processed"], "--train-limit", "64", "--dev-limit", "24", "--test-limit", "24", "--max-steps", "0", "--scan-limit", "0", "--gains", "0.9,1.0", "--no-plot"], fallback=True, notes="synthetic TIMIT processed fallback")

    return tasks


def task_to_dict(task: TaskSpec) -> dict[str, Any]:
    data = asdict(task)
    data["script"] = str(task.script)
    data["workdir"] = str(task.workdir)
    return data


def _replace_flag(args: list[str], flag: str, value: str) -> list[str]:
    updated = list(args)
    for idx, token in enumerate(updated[:-1]):
        if token == flag:
            updated[idx + 1] = value
            return updated
    return updated


def _drop_flag(args: list[str], flag: str) -> list[str]:
    return [token for token in args if token != flag]


def apply_overrides(
    task: TaskSpec,
    *,
    epochs_override: int | None,
    scan_epochs_override: int | None,
    enable_eprop: bool,
) -> TaskSpec:
    args = list(task.args)
    if epochs_override is not None:
        args = _replace_flag(args, "--epochs", str(int(epochs_override)))
    if scan_epochs_override is not None and "--scan-epochs" in args:
        args = _replace_flag(args, "--scan-epochs", str(int(scan_epochs_override)))
    if enable_eprop:
        args = _drop_flag(args, "--no-eprop")
    return TaskSpec(
        name=task.name,
        group=task.group,
        script=task.script,
        workdir=task.workdir,
        args=args,
        uses_fallback_data=task.uses_fallback_data,
        notes=task.notes,
    )


def should_skip_for_cola_only(task: TaskSpec) -> bool:
    lowered = task.name.lower()
    return "fptt_only" in lowered or "bptt_only" in lowered


METRIC_PATTERNS = [
    re.compile(r"^\[.*\]\s+test_acc=.*$", re.MULTILINE),
    re.compile(r"^\[.*\]\s+test_mse=.*$", re.MULTILINE),
    re.compile(r"^\[.*\]\s+test_loss=.*$", re.MULTILINE),
    re.compile(r"^\[done\].*$", re.MULTILINE),
    re.compile(r"^\[report\].*$", re.MULTILINE),
]


def parse_metric_lines(text: str) -> list[str]:
    found: list[str] = []
    for pattern in METRIC_PATTERNS:
        for match in pattern.findall(text):
            line = match.strip()
            if line and line not in found:
                found.append(line)
    return found[-8:]


def run_task(task: TaskSpec, env: dict[str, str], runs_root: Path) -> dict[str, Any]:
    task_run_dir = ensure_dir(runs_root / task.group / task.name)
    log_path = task_run_dir / "run.log"
    cmd = [PYTHON, str(task.script), *task.args]
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(task.workdir),
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
    )
    duration = time.perf_counter() - start
    combined = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
    log_path.write_text(combined, encoding="utf-8")
    result = {
        "name": task.name,
        "group": task.group,
        "script": str(task.script),
        "workdir": str(task.workdir),
        "args": task.args,
        "uses_fallback_data": bool(task.uses_fallback_data),
        "notes": task.notes,
        "returncode": int(proc.returncode),
        "duration_sec": float(round(duration, 3)),
        "status": "ok" if proc.returncode == 0 else "failed",
        "log_path": str(log_path),
        "metric_lines": parse_metric_lines(combined),
        "stdout_tail": combined.splitlines()[-20:],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        type=str,
        default="all",
        choices=["all", "rnn_classification", "rnn_regression", "rnn_lm", "cnn_classification", "cnn_regression", "snn"],
    )
    parser.add_argument("--names", type=str, default=None, help="Comma-separated exact task names to run.")
    parser.add_argument("--match", type=str, default=None, help="Run only tasks whose name contains this substring.")
    parser.add_argument("--runs-root", type=str, default=None, help="Directory for logs and summary JSON.")
    parser.add_argument("--epochs-override", type=int, default=None, help="Override --epochs for tasks that expose it.")
    parser.add_argument("--scan-epochs-override", type=int, default=None, help="Override --scan-epochs for tasks that expose it.")
    parser.add_argument("--enable-eprop", action="store_true", help="Remove --no-eprop so e-prop is included.")
    parser.add_argument("--cola-only", action="store_true", help="Run only the COLA/Local Rule model inside multi-method tasks.")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    runs_root = Path(args.runs_root) if args.runs_root else DEFAULT_RUNS_ROOT
    assets = prepare_fallback_assets()
    tasks = build_tasks(assets, runs_root)
    if args.group != "all":
        tasks = [t for t in tasks if t.group == args.group]
    if args.names:
        wanted = {part.strip() for part in str(args.names).split(",") if part.strip()}
        tasks = [t for t in tasks if t.name in wanted]
    if args.match:
        needle = str(args.match).lower()
        tasks = [t for t in tasks if needle in t.name.lower()]
    if args.cola_only:
        tasks = [t for t in tasks if not should_skip_for_cola_only(t)]
    tasks = [
        apply_overrides(
            t,
            epochs_override=args.epochs_override,
            scan_epochs_override=args.scan_epochs_override,
            enable_eprop=bool(args.enable_eprop),
        )
        for t in tasks
    ]

    if args.list:
        payload = {
            "group": args.group,
            "runs_root": str(runs_root),
            "assets": assets,
            "tasks": [task_to_dict(t) for t in tasks],
        }
        print(json.dumps(payload, indent=2))
        return

    env = common_env()
    if args.cola_only:
        env["COLA_ONLY"] = "1"
    results: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks, start=1):
        print(f"[suite] ({idx}/{len(tasks)}) {task.group}:{task.name}", flush=True)
        results.append(run_task(task, env, runs_root))

    summary = {
        "group": args.group,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs_root": str(runs_root),
        "assets": assets,
        "results": results,
        "ok_count": sum(1 for r in results if r["status"] == "ok"),
        "failed_count": sum(1 for r in results if r["status"] != "ok"),
    }
    ensure_dir(runs_root)
    suffix_parts = [args.group]
    if args.names:
        suffix_parts.append(_safe_token(args.names))
    if args.match:
        suffix_parts.append(_safe_token(args.match))
    if args.epochs_override is not None:
        suffix_parts.append(f"ep{int(args.epochs_override)}")
    if args.scan_epochs_override is not None:
        suffix_parts.append(f"scan{int(args.scan_epochs_override)}")
    if args.enable_eprop:
        suffix_parts.append("eprop")
    if args.cola_only:
        suffix_parts.append("cola")
    summary_path = runs_root / f"summary_{'_'.join(suffix_parts)}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[suite] summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
