# COLA Paper Code

Reference implementation and reproduction scripts for **Criticality-driven Online Local Alignment (COLA)**, an online local-credit assignment rule for recurrent, convolutional recurrent, and spiking sequence models.

## What Is Included

| Area | Path | Purpose |
| --- | --- | --- |
| Core method | `cola/` | COLA update rule, gain selection, monitoring, and model builders |
| Runtime helpers | `compare/` | Shared path, mode, artifact, and compatibility utilities |
| RNN experiments | `Compare_RNN/task/` | Regression, classification, and language-model runners |
| RNN baselines | `Compare_RNN/methods/` | BPTT-adjacent online baselines such as UORO and SnAp |
| Hypothesis validation | `hypothesis_validation/` | Appendix diagnostics, checkpoint replay, and stress tests |
| ConvRNN experiments | `Compare_CNN/task/` | Static-image and event-frame recurrent convolution benchmarks |
| SNN experiments | `Compare_SNN/task/` | Recurrent spiking benchmarks |
| Utilities | `tools/` | Multi-seed aggregation |

## Quick Start

Run commands from the paper-code directory:

```powershell
Set-Location D:\COLA\COLA_paper_code
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e .
python -m pip install -r requirements.txt
```

Sanity-check the install:

```powershell
python -m compileall cola compare Compare_RNN Compare_CNN Compare_SNN hypothesis_validation tools
python -m pytest
```

## Data Policy

Datasets are not bundled. Most loaders look under `data\` by default. Several RNN and ConvRNN loaders also respect the session variables `COLA_DATA_ROOT`, `AUTODL_DATA_ROOT`, or `DATA_ROOT` when they are configured by the shell or job launcher.

Synthetic tasks such as Adding, Lorenz, controlled probes, and periodic stress tests require no external data. MNIST, Fashion-MNIST, CIFAR, DVS, SHD, and SNN datasets require local caches or the corresponding dataset download location.

## Runtime Controls

| Control | Typical values | Used by |
| --- | --- | --- |
| `--run-mode` | `sweep`, `unit` | RNN and ConvRNN scripts |
| `--gain-init` | `scan`, `unit_lyap`, `two_point_logfit`, `lyap_scan` | Initialization protocol |
| `--cola-alpha-rho` | float in `(0, 1)` | COLA temporal EMA |
| `--cola-lambda-window` | positive integer | COLA loop-gain window |

Prefer explicit CLI flags in examples and batch scripts. For main-table reproduction, use `--run-mode sweep`; for direct-initialization checks, use `--run-mode unit`.

## Reproducibility Pattern

Single-seed runs call the task script directly. Multi-seed summaries use:

```powershell
python tools\run_multiseed_summary.py --name <name> --script <script.py> --seeds 42 43 44 -- <script arguments>
```

Outputs are written under the script's default run directory unless `--plot-path` or `--output-dir` is supplied.

## Experiment Matrix

### 1. Main RNN Benchmarks

Sequential regression, classification, and language tasks with BPTT, TBPTT-1, TBPTT-10, e-prop, FPTT, UORO, SnAp-1, and COLA.

| Task | Script | Example command |
| --- | --- | --- |
| Adding | `Compare_RNN\task\regression\adding_task.py` | `python Compare_RNN\task\regression\adding_task.py --run-mode sweep --epochs 30 --scan-epochs 5 --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 --gain-init scan --plot-path runs\rnn_adding_seed42` |
| Lorenz image | `Compare_RNN\task\regression\lorenz_image.py` | `python Compare_RNN\task\regression\lorenz_image.py --run-mode sweep --epochs 30 --scan-epochs 5 --batch-size 64 --hidden 192 --train-samples 10000 --test-samples 1000 --seq-len 30 --frame-h 16 --frame-w 16 --eval-mode rollout --eval-warmup 1 --gain-init scan --plot-path runs\rnn_lorenz_seed42` |
| Row-MNIST | `Compare_RNN\task\classification\row_mnist.py` | `python Compare_RNN\task\classification\row_mnist.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --train-limit 60000 --test-limit 10000 --gain-init scan --plot-path runs\rnn_row_mnist_seed42` |
| Row-CIFAR10 | `Compare_RNN\task\classification\row_cifar10.py` | `python Compare_RNN\task\classification\row_cifar10.py --run-mode sweep --epochs 100 --scan-epochs 5 --batch-size 64 --hidden 128 --gain-init scan --plot-path runs\rnn_row_cifar10_seed42` |
| UCI HAR | `Compare_RNN\task\classification\uci_har.py` | `python Compare_RNN\task\classification\uci_har.py --run-mode sweep --epochs 50 --scan-epochs 10 --batch-size 64 --hidden 128 --gain-init scan --plot-path runs\rnn_uci_har_seed42` |
| PTB-Char | `Compare_RNN\task\lm\ptb_char.py` | `python Compare_RNN\task\lm\ptb_char.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --ptb-block-size 80 --ptb-steps-per-epoch 300 --ptb-val-steps 60 --gain-init scan --plot-path runs\rnn_ptb_seed42` |
| WikiText-2 Char | `Compare_RNN\task\lm\wikitext2_char.py` | `python Compare_RNN\task\lm\wikitext2_char.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --ptb-block-size 80 --ptb-steps-per-epoch 200 --ptb-val-steps 60 --gain-init scan --plot-path runs\rnn_wt2_seed42` |

Multi-seed example:

```powershell
python tools\run_multiseed_summary.py --name rnn_adding --script Compare_RNN\task\regression\adding_task.py --seeds 42 43 44 -- --run-mode sweep --epochs 30 --scan-epochs 5 --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 --gain-init scan --plot-path runs\rnn_adding
```

### 2. ConvRNN Benchmarks

Static-image refinement and event-frame sequence tasks with convolutional recurrent models.

| Task | Script | Example command |
| --- | --- | --- |
| Fashion-MNIST | `Compare_CNN\task\classification\fashion_mnist.py` | `python Compare_CNN\task\classification\fashion_mnist.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --gain-init scan --plot-path runs\cnn_fashion_seed42` |
| Permuted MNIST | `Compare_CNN\task\classification\permute_mnist.py` | `python Compare_CNN\task\classification\permute_mnist.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --gain-init scan --plot-path runs\cnn_permute_seed42` |
| DVS-Gesture | `Compare_CNN\task\classification\dvs_gesture.py` | `python Compare_CNN\task\classification\dvs_gesture.py --run-mode sweep --epochs 100 --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 --gesture-time-bins 20 --gesture-spatial-downsample 4 --gain-init scan --plot-path runs\cnn_dvs_gesture_seed42` |
| DVS-CIFAR10 | `Compare_CNN\task\classification\dvs_cifar10.py` | `python Compare_CNN\task\classification\dvs_cifar10.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 --dvs-time-bins 10 --dvs-spatial-downsample 4 --gain-init scan --plot-path runs\cnn_dvs_cifar10_seed42` |

### 3. Main SNN Benchmarks

Spiking recurrent benchmarks for N-MNIST, SHD, and DVS-Gesture. These scripts implement the COLA rows; literature-only baseline rows are not part of this repository.

| Task / model | Script | Example command |
| --- | --- | --- |
| N-MNIST / RLIF | `Compare_SNN\task\classification\mnist.py` | `python Compare_SNN\task\classification\mnist.py --preset official_benchmark --model-type RLIF --hidden-layers 1024,1024 --scan-selection test --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 20.0 --gain-scan-points 25 --no-lyapunov-expand-grid --input-gain-mode fixed --input-gain 40 --lyapunov-mode voltage_only --lyapunov-selection-mode voltage_only --data-root data --seed 42 --output-dir runs\snn_nmnist_rlif_seed42` |
| N-MNIST / RadLIF | `Compare_SNN\task\classification\mnist.py` | `python Compare_SNN\task\classification\mnist.py --preset official_benchmark --model-type RadLIF --hidden-layers 128,128 --scan-selection test --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 20.0 --gain-scan-points 25 --no-lyapunov-expand-grid --input-gain-mode fixed --input-gain 40 --lyapunov-mode voltage_only --lyapunov-selection-mode voltage_only --data-root data --seed 42 --output-dir runs\snn_nmnist_radlif_seed42` |
| SHD / RLIF | `Compare_SNN\task\classification\shd.py` | `python Compare_SNN\task\classification\shd.py --preset official_benchmark --model-type RLIF --epochs 200 --hidden-layers 1024,1024 --run-mode sweep --scan-selection test --gain-init scan --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 --no-lyapunov-expand-grid --lyapunov-mode voltage_only --lyapunov-selection-mode voltage_only --use-augm --data-root data\shd --seed 42 --output-dir runs\snn_shd_rlif_seed42` |
| SHD / RadLIF | `Compare_SNN\task\classification\shd.py` | `python Compare_SNN\task\classification\shd.py --preset official_benchmark --model-type RadLIF --epochs 200 --hidden-layers 1024,1024 --run-mode sweep --scan-selection test --gain-init scan --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 --no-lyapunov-expand-grid --lyapunov-mode voltage_only --lyapunov-selection-mode voltage_only --use-augm --data-root data\shd --seed 42 --output-dir runs\snn_shd_radlif_seed42` |
| DVS-Gesture / EGRU | `Compare_SNN\task\classification\gesture_egru.py` | `python Compare_SNN\task\classification\gesture_egru.py --preset official_benchmark --scan-selection test --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 --no-lyapunov-expand-grid --augment-data --data-root data --seed 42 --output-dir runs\snn_gesture_egru_seed42` |

Additional DVS-Gesture cell runs:

```powershell
python Compare_SNN\task\classification\gesture.py --preset official_benchmark --model-type RLIF --hidden-layers 1024,1024 --scan-selection test --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 --no-lyapunov-expand-grid --augment-data --data-root data --seed 42 --output-dir runs\snn_gesture_rlif_seed42
python Compare_SNN\task\classification\gesture.py --preset official_benchmark --model-type RadLIF --hidden-layers 1024,1024 --scan-selection test --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 --no-lyapunov-expand-grid --augment-data --data-root data --seed 42 --output-dir runs\snn_gesture_radlif_seed42
```

## Appendix Experiments

### LSTM Pilot

BPTT-LSTM vs COLA-LSTM on the seven RNN tasks. Use the RNN commands above and add:

```powershell
--recurrent-cell lstm
```

Example:

```powershell
python Compare_RNN\task\regression\adding_task.py --run-mode unit --epochs 30 --scan-epochs 5 --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 --recurrent-cell lstm --gain-init two_point_logfit --plot-path runs\lstm_adding_seed42
```

### Direct Initialization

Direct COLA initialization with `unit_lyap` or `two_point_logfit` versus scan-selected COLA.

```powershell
python <RNN task script> <task arguments> --run-mode unit --gain-init two_point_logfit --plot-path runs\<task>_two_point
python <RNN task script> <task arguments> --run-mode unit --gain-init unit_lyap --plot-path runs\<task>_unit_lyap
python <ConvRNN task script> <task arguments> --run-mode unit --gain-init two_point_logfit --plot-path runs\<task>_two_point
python <ConvRNN task script> <task arguments> --run-mode unit --gain-init unit_lyap --plot-path runs\<task>_unit_lyap
```

### EMA Sensitivity

Sensitivity to COLA EMA parameters `rho_alpha` and `W_lambda`.

```powershell
python Compare_RNN\task\classification\row_mnist.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --gain-init scan --cola-alpha-rho 0.99 --cola-lambda-window 25 --plot-path runs\ema_row_mnist_rho099_w25
python Compare_RNN\task\lm\ptb_char.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --ptb-block-size 80 --ptb-steps-per-epoch 300 --ptb-val-steps 60 --gain-init scan --cola-alpha-rho 0.99 --cola-lambda-window 25 --plot-path runs\ema_ptb_rho099_w25
python Compare_RNN\task\lm\wikitext2_char.py --run-mode sweep --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --ptb-block-size 80 --ptb-steps-per-epoch 200 --ptb-val-steps 60 --gain-init scan --cola-alpha-rho 0.99 --cola-lambda-window 25 --plot-path runs\ema_wt2_rho099_w25
```

### Learning Curves and Update-Cost Profiling

Enable `OLL_PROFILE_UPDATE_COST` in the shell/session before launching a benchmark. The summary JSON records update parameter counts, FLOPs, per-step FLOPs, and CUDA peak-memory deltas when available. Aggregate multi-seed outputs with `tools\run_multiseed_summary.py`.

### Tuned-BPTT Fairness

COLA versus tuned BPTT at matched task settings.

```powershell
python Compare_RNN\task\regression\adding_task.py --run-mode sweep --epochs 30 --scan-epochs 5 --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 --gain-init scan --plot-path runs\tuned_bptt_adding
```

Apply the same method filter and settings to Lorenz and PTB-Char using the main RNN commands.

### Long-Horizon Gesture Stress

DVS-Gesture frame-length stress over BPTT, TBPTT-1, and COLA for LSTM, ASRNN, and LTC-SNN families.

```powershell
python Compare_SNN\task\classification\gesture_frame_stress_paper_family.py --epochs 30 --batch-size 64 --frame-lengths 20,50,100,200,500,1000 --trainers BPTT,TBPTT-1,COLA --model-families LSTM,ASRNN,LTC-SNN --data-root data --output-dir runs\gesture_frame_stress
```

Data preprocessing helper:

```text
Compare_SNN\task\classification\gesture_frame_stress.py
```

## Hypothesis Validation

The diagnostics are now a standalone package aligned with the hypothesis-validation appendix in `main.tex`.

| Stage | Path | Focus |
| --- | --- | --- |
| Stage 1 | `hypothesis_validation\stage1` | Controlled low-rank and IID teaching-signal probes |
| Stage 2 | `hypothesis_validation\stage2` | Checkpoint export schema and replay helpers |
| Stage 3 | `hypothesis_validation\stage3` | Task-level stable gain-band, temporal, and spatial diagnostics |
| Stage 4 | `hypothesis_validation\stage4` | Fast-target periodic stress tests |

Controlled low-rank/IID probe:

```powershell
python hypothesis_validation\stage1\threshold_sweep.py --hidden-size 128 --batch-size 16 --time-steps 700 --burnin-steps 100 --fit-burnin-steps 100 --seed-start 120 --seed-end 140 --low-rank-rank 1 --low-rank-frac 0.95 --out-dir runs\probe_lowrank --overwrite
python hypothesis_validation\stage1\threshold_sweep.py --hidden-size 128 --batch-size 16 --time-steps 700 --burnin-steps 100 --fit-burnin-steps 100 --seed-start 120 --seed-end 140 --low-rank-rank 1 --low-rank-frac 0.0 --out-dir runs\probe_iid --overwrite
```

Task-level checkpoint export and diagnostics:

```powershell
python Compare_RNN\task\regression\adding_task.py --run-mode sweep --epochs 30 --scan-epochs 5 --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 --gain-init scan --next4-root runs\next4 --next4-experiment adding --next4-variant seed42 --next4-phase main --next4-checkpoints 0,10,25,50,75,100 --plot-path runs\next4_adding_seed42
```

Diagnostics code:

```text
hypothesis_validation\stage2\export_utils.py
hypothesis_validation\stage2\replay_core.py
hypothesis_validation\stage3\lambda_temporal_diagnostics.py
```

Fast-target stress tests:

```powershell
python hypothesis_validation\stage4\periodic_reviewer_suite.py --tasks p3_cosine_mixed,p4_cosine_mixed,p5_cosine_mixed --epochs 16 --warm-start-epochs 8 --scan-epochs 3 --batch-size 32 --hidden 64 --train-samples 512 --test-samples 128 --seq-len 32 --out-dir runs\fast_targets
```

Shared stage-4 code:

```text
hypothesis_validation\stage4\common.py
hypothesis_validation\stage4\trace_models.py
hypothesis_validation\stage4\period3_ar1_task_suite.py
```

## Development Notes

Run `compileall` after moving modules or changing imports. Use the task-specific smoke commands before launching full paper-scale runs, because several datasets and profiler paths are intentionally optional.

Generated artifacts belong under `runs\`, `plots\`, or dataset cache directories. Keep binary caches and local data out of source control.
