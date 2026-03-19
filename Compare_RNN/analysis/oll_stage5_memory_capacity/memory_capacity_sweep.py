"""Analysis script for memory capacity sweep experiments and diagnostics."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
CORE_DIR = HERE.parents[1] / "oll_stage1_probe"
if str(CORE_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(CORE_DIR))

from probe_core import (  # noqa: E402
    ScanConfig,
    estimate_lle_benettin,
    generate_inputs,
    init_base_weights,
    simulate_tanh_rnn,
    split_rngs,
)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _apply_plot_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman"],
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stix",
        }
    )


def _ridge_regression(X: np.ndarray, Y: np.ndarray, ridge: float) -> np.ndarray:
    """Solve (X^T X + ridge I) W = X^T Y."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    xtx = X.T @ X
    n = int(xtx.shape[0])
    xtx = xtx + float(ridge) * np.eye(n, dtype=np.float64)
    xty = X.T @ Y
    return np.linalg.solve(xtx, xty)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute R^2 per column."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mse = np.mean((y_true - y_pred) ** 2, axis=0)
    var = np.var(y_true, axis=0) + eps
    return 1.0 - (mse / var)


def _memory_capacity(
    states: np.ndarray,
    inputs: np.ndarray,
    *,
    burnin: int,
    max_delay: int,
    train_len: int,
    test_len: int,
    ridge: float,
) -> dict[str, Any]:
    """Compute memory capacity from linear readout on past inputs.

    states: (T, H, B)
    inputs: (T, 1, B)
    """
    time_steps = int(states.shape[0])
    burnin = int(burnin)
    max_delay = int(max_delay)
    train_len = int(train_len)
    test_len = int(test_len)

    start = burnin + max_delay
    mid = start + train_len
    end = mid + test_len
    if end >= time_steps:
        raise ValueError("Not enough time steps for requested split.")

    # Flatten time and batch into samples.
    X_train = states[start:mid].transpose(0, 2, 1).reshape(-1, states.shape[1])
    X_test = states[mid:end].transpose(0, 2, 1).reshape(-1, states.shape[1])

    # Build target matrix for all delays.
    u = inputs[:, 0, :]
    Y_train = []
    Y_test = []
    for d in range(1, max_delay + 1):
        y_train = u[start - d : mid - d].reshape(-1)
        y_test = u[mid - d : end - d].reshape(-1)
        Y_train.append(y_train)
        Y_test.append(y_test)
    Y_train = np.stack(Y_train, axis=1)
    Y_test = np.stack(Y_test, axis=1)

    W = _ridge_regression(X_train, Y_train, ridge)
    Y_pred = X_test @ W
    r2 = _r2_score(Y_test, Y_pred)
    r2 = np.maximum(0.0, r2)
    mc = float(np.sum(r2))
    return {"mc": mc, "r2": r2.tolist()}


def _compute_for_seed(cfg: ScanConfig, seed: int, args: argparse.Namespace) -> dict[str, Any]:
    rngs = split_rngs(int(seed))
    inputs = generate_inputs(rngs["inputs"], cfg)
    w_hh_base, w_xh, bias, _low_rank_basis = init_base_weights(rngs["recurrent"], cfg)

    gains = np.linspace(float(args.gain_min), float(args.gain_max), int(args.gain_points), dtype=np.float64)
    mc_vals = []
    lle_vals = []
    for g in gains:
        w_hh = float(g) * w_hh_base
        _pre, states, u_seq = simulate_tanh_rnn(w_hh, w_xh, bias, inputs)
        mc_info = _memory_capacity(
            states,
            inputs,
            burnin=int(args.burnin_steps),
            max_delay=int(args.max_delay),
            train_len=int(args.train_len),
            test_len=int(args.test_len),
            ridge=float(args.ridge),
        )
        lle = estimate_lle_benettin(w_hh, u_seq, int(args.burnin_steps), rngs["scan"])
        mc_vals.append(float(mc_info["mc"]))
        lle_vals.append(float(lle))

    return {
        "seed": int(seed),
        "gains": gains.tolist(),
        "mc": mc_vals,
        "lle": lle_vals,
    }


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    seeds = list(range(int(args.seed_start), int(args.seed_end) + 1))

    scenarios = []
    if "low_rank" in args.scenarios:
        scenarios.append({"name": f"low_rank_R{int(args.rank)}", "w_hh_mode": "low_rank", "rank": int(args.rank)})
    if "iid" in args.scenarios:
        scenarios.append({"name": "iid_random", "w_hh_mode": "iid", "rank": 0})

    results = []
    for sc in scenarios:
        cfg = ScanConfig(
            hidden_size=int(args.hidden_size),
            batch_size=int(args.batch_size),
            time_steps=int(args.time_steps),
            burnin_steps=int(args.burnin_steps),
            input_dim=1,
            input_mode=str(args.input_mode),
            input_std=float(args.input_std),
            poisson_rate=float(args.poisson_rate),
            w_hh_mode=str(sc["w_hh_mode"]),
            low_rank_rank=int(sc.get("rank", 1)),
            low_rank_frac=float(args.low_rank_frac),
        )
        rows = []
        for seed in seeds:
            rows.append(_compute_for_seed(cfg, seed, args))

        gains = np.array(rows[0]["gains"], dtype=np.float64)
        mc_mat = np.array([r["mc"] for r in rows], dtype=np.float64)
        lle_mat = np.array([r["lle"] for r in rows], dtype=np.float64)
        results.append(
            {
                "name": sc["name"],
                "config": asdict(cfg),
                "seeds": rows,
                "gains": gains.tolist(),
                "mc_mean": np.mean(mc_mat, axis=0).tolist(),
                "mc_std": np.std(mc_mat, axis=0).tolist(),
                "lle_mean": np.mean(lle_mat, axis=0).tolist(),
                "lle_std": np.std(lle_mat, axis=0).tolist(),
            }
        )

    return {
        "scenarios": results,
        "seeds": seeds,
        "max_delay": int(args.max_delay),
    }


def plot_results(results: dict[str, Any], out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[PLOT] matplotlib unavailable ({exc}); skipping plots.")
        return

    scenarios = results.get("scenarios", [])
    if not scenarios:
        print("[PLOT] No scenarios found.")
        return

    _apply_plot_style()

    colors = plt.cm.tab10(np.linspace(0.0, 0.8, len(scenarios)))
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.2), constrained_layout=True, sharex=True)

    for idx, sc in enumerate(scenarios):
        gains = np.array(sc["gains"], dtype=np.float64)
        mc_mean = np.array(sc["mc_mean"], dtype=np.float64)
        mc_std = np.array(sc["mc_std"], dtype=np.float64)
        lle_mean = np.array(sc["lle_mean"], dtype=np.float64)
        lle_std = np.array(sc["lle_std"], dtype=np.float64)

        label = sc["name"].replace("_", " ")
        axes[0].plot(gains, mc_mean, color=colors[idx], label=label)
        axes[0].fill_between(gains, mc_mean - mc_std, mc_mean + mc_std, color=colors[idx], alpha=0.2)

        axes[1].plot(gains, lle_mean, color=colors[idx], label=label)
        axes[1].fill_between(gains, lle_mean - lle_std, lle_mean + lle_std, color=colors[idx], alpha=0.2)

    axes[0].set_ylabel("Memory capacity")
    axes[1].set_ylabel("Max Lyapunov exponent")
    axes[1].set_xlabel("Gain g")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.3)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out_dir / "mc_gain_sweep.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "mc_gain_sweep.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory capacity sweep vs gain")
    parser.add_argument("--seed-start", type=int, default=120)
    parser.add_argument("--seed-end", type=int, default=129)
    parser.add_argument("--input-mode", type=str, default="gaussian", choices=["gaussian", "poisson"])
    parser.add_argument("--input-std", type=float, default=0.05)
    parser.add_argument("--poisson-rate", type=float, default=5.0)

    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--time-steps", type=int, default=3000)
    parser.add_argument("--burnin-steps", type=int, default=200)

    parser.add_argument("--max-delay", type=int, default=100)
    parser.add_argument("--train-len", type=int, default=1500)
    parser.add_argument("--test-len", type=int, default=800)
    parser.add_argument("--ridge", type=float, default=1e-4)

    parser.add_argument("--low-rank-frac", type=float, default=0.95)
    parser.add_argument("--rank", type=int, default=1)

    parser.add_argument("--gain-min", type=float, default=0.6)
    parser.add_argument("--gain-max", type=float, default=1.4)
    parser.add_argument("--gain-points", type=int, default=17)

    parser.add_argument("--scenarios", type=str, default="low_rank,iid")
    parser.add_argument("--plot-only", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    args.scenarios = [s.strip() for s in str(args.scenarios).split(",") if s.strip()]

    stamp = _timestamp()
    if args.out_dir is not None:
        out_dir = Path(str(args.out_dir))
        if out_dir.exists() and not bool(args.overwrite):
            raise SystemExit(f"[OUT] {out_dir} exists; pass --overwrite to write into it.")
        _ensure_dir(out_dir)
    else:
        out_dir = Path("paper_figure") / f"stage5_memory_capacity_{stamp}"
        _ensure_dir(out_dir)
    print(f"[OUT] {out_dir}")

    if args.plot_only is not None:
        data = json.loads(Path(args.plot_only).read_text(encoding="utf-8"))
        plot_results(data, out_dir)
        return

    results = run_sweep(args)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_results(results, out_dir)


if __name__ == "__main__":
    main()
