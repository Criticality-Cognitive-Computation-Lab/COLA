# COLA

Official code for *Global Credit Assignment via Dynamical Criticality*. COLA (Criticality-driven Online Local Alignment) is an online local credit assignment rule for recurrent, convolutional recurrent, and spiking sequence models.

## Quick Start

From the repository root, install the benchmark dependencies with Python 3.10 or newer. [Package metadata](pyproject.toml)

```bash
python -m pip install -r requirements.txt
```

Run a small Adding experiment. It generates its own data and scans two candidate gains when `COLA_RUN_MODE` is unset.

```bash
python -m Compare_RNN.task.regression.adding_task --epochs 1 --scan-epochs 1 --batch-size 4 --hidden 8 --train-samples 24 --test-samples 8 --seq-len 6 --gains 0.5,1.0 --plot-path runs/quickstart/adding
```

Look for the `[SCAN]` lines in the terminal. Here, `--plot-path` sets the output prefix. The runner writes `runs/quickstart/adding_summary.json`, `runs/quickstart/adding_summary.csv`, and plots with the same prefix. Benchmark scripts also support direct execution by file path.

## Gain Initialization

RNN, ConvRNN, and SHD resolve the run mode in this order: the `--run-mode` flag, the `COLA_RUN_MODE` environment variable, then the built-in default.

| Run mode | Default gain initializer | Behavior |
| --- | --- | --- |
| `sweep` (default) | `scan` | Evaluate a task-specific gain grid, measure Lyapunov exponents, and select a gain with the task's scan criteria. |
| `unit` | `two_point_logfit` | Estimate one initialization gain using a two-point Lyapunov fit. |

Use `--run-mode sweep` to override an environment setting. Set `--gains` to supply a comma-separated candidate grid on scripts that support it. Some scripts also accept `--gain-init unit_lyap` or `--gain-init lyap_scan`. Run a script with `--help` to see its choices. N-MNIST and DVS-Gesture SNN recipes use their own scan options.

## Reproduce the Experiments

| Experiment family | Tasks | Commands |
| --- | --- | --- |
| RNN | Adding, Lorenz image, Row-MNIST, Row-CIFAR10, UCI HAR, PTB-Char, WikiText-2 Char | [RNN recipes](docs/reproduction.md#rnn-benchmarks) |
| ConvRNN | Fashion-MNIST, permuted MNIST, DVS-Gesture, DVS-CIFAR10 | [ConvRNN recipes](docs/reproduction.md#convrnn-benchmarks) |
| SNN | RLIF and RadLIF on N-MNIST, SHD, and DVS-Gesture, plus EGRU on DVS-Gesture | [SNN recipes](docs/reproduction.md#snn-benchmarks) |
| Appendix | LSTM, direct initialization, EMA sensitivity, cost profiling, BPTT comparisons, and long-horizon Gesture | [Appendix recipes](docs/reproduction.md#appendix-experiments) |
| Hypothesis validation | Controlled teaching-signal probes, checkpoint replay, stability diagnostics, and periodic stress tests | [Validation recipes](docs/reproduction.md#hypothesis-validation) |

The multi-seed launcher manages seeds and plot prefixes for tasks that emit `*_summary.json`. It writes `seed_metrics.csv` and `mean_std.csv` under `runs/multiseed/<name>/<stamp>/`. Pass `--out-root` before `--` to choose another destination. SNN scripts typically take an `--output-dir` directory. [Multi-seed example](docs/reproduction.md#multi-seed-adding)

## Datasets

Adding, Lorenz, controlled probes, and periodic stress tests generate their own inputs. Data-backed benchmarks require a local cache or access to their dataset source. Most loaders look under `data/`. Several RNN and ConvRNN loaders search directories set through `COLA_DATA_ROOT`, `AUTODL_DATA_ROOT`, and `DATA_ROOT` in that order. SNN recipes show the appropriate `--data-root` for each script. [Dataset lookup code](compare/paths.py)

## Repository Layout

| Path | Contents |
| --- | --- |
| [`cola/`](cola/) | Core update rule, gain selection, monitoring, and model builders |
| [`compare/`](compare/) | Shared benchmark configuration, paths, runtime, and reporting |
| [`Compare_RNN/task/`](Compare_RNN/task/) | RNN task runners |
| [`Compare_RNN/methods/`](Compare_RNN/methods/) | Shared RNN baselines |
| [`Compare_CNN/task/`](Compare_CNN/task/) | ConvRNN task runners |
| [`Compare_SNN/task/`](Compare_SNN/task/) | SNN task runners |
| [`hypothesis_validation/`](hypothesis_validation/) | Diagnostics, checkpoint replay, and stress tests |
| [`tools/`](tools/) | Multi-seed launcher and aggregation |

## Verify the Installation

```bash
python -m pip install pytest
python -m pytest -q
python -m compileall -q cola compare Compare_RNN Compare_CNN Compare_SNN hypothesis_validation tools
```

For questions about reproducing the results, use the [issue tracker](https://github.com/Criticality-Cognitive-Computation-Lab/COLA/issues) or email [bot.wentao@gmail.com](mailto:bot.wentao@gmail.com).
