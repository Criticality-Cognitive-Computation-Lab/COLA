# COLA Experiment Reproduction

Run all commands from the repository root. Commands in this guide use Bash line continuations. In another shell, put each Python command on one line and use your shell's syntax to set any environment variables. See the [README](../README.md) for installation, dataset locations, and a dataset-free test.

The benchmark commands specify the gain-selection settings explicitly. In RNN, ConvRNN, and SHD, scheduled runs can also set the mode through the `COLA_RUN_MODE` environment variable. A `--run-mode` flag on the command takes precedence.

- [RNN benchmarks](#rnn-benchmarks)
- [ConvRNN benchmarks](#convrnn-benchmarks)
- [SNN benchmarks](#snn-benchmarks)
- [Appendix experiments](#appendix-experiments)
- [Hypothesis validation](#hypothesis-validation)

## RNN Benchmarks

These regression, classification, and language-model runners compare COLA with baselines such as BPTT, TBPTT, RFLO, FPTT, UORO, and SnAp-1. Available methods vary by task.

### Adding

```bash
python Compare_RNN/task/regression/adding_task.py --run-mode sweep --epochs 30 --scan-epochs 5 \
  --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 \
  --gain-init scan --plot-path runs/rnn_adding_seed42
```

### Lorenz image

```bash
python Compare_RNN/task/regression/lorenz_image.py --run-mode sweep --epochs 30 --scan-epochs 5 \
  --batch-size 64 --hidden 192 --train-samples 10000 --test-samples 1000 --seq-len 30 \
  --frame-h 16 --frame-w 16 --eval-mode rollout --eval-warmup 1 --gain-init scan \
  --plot-path runs/rnn_lorenz_seed42
```

### Row-MNIST

```bash
python Compare_RNN/task/classification/row_mnist.py --run-mode sweep --epochs 50 --scan-epochs 5 \
  --batch-size 64 --hidden 128 --train-limit 60000 --test-limit 10000 --gain-init scan \
  --plot-path runs/rnn_row_mnist_seed42
```

### Row-CIFAR10

```bash
python Compare_RNN/task/classification/row_cifar10.py --run-mode sweep --epochs 100 \
  --scan-epochs 5 --batch-size 64 --hidden 128 --gain-init scan \
  --plot-path runs/rnn_row_cifar10_seed42
```

### UCI HAR

```bash
python Compare_RNN/task/classification/uci_har.py --run-mode sweep --epochs 50 --scan-epochs 5 \
  --batch-size 64 --hidden 128 --gain-init scan --plot-path runs/rnn_uci_har_seed42
```

### PTB-Char

```bash
python Compare_RNN/task/lm/ptb_char.py --run-mode sweep --epochs 50 --scan-epochs 5 \
  --batch-size 64 --hidden 128 --ptb-block-size 80 --ptb-steps-per-epoch 300 --ptb-val-steps 60 \
  --gain-init scan --plot-path runs/rnn_ptb_seed42
```

### WikiText-2 Char

```bash
python Compare_RNN/task/lm/wikitext2_char.py --run-mode sweep --epochs 50 --scan-epochs 5 \
  --batch-size 64 --hidden 128 --ptb-block-size 80 --ptb-steps-per-epoch 200 --ptb-val-steps 60 \
  --gain-init scan --plot-path runs/rnn_wt2_seed42
```

### Multi-seed Adding

The launcher sets each run's seed and plot prefix. Set `--out-root` before the separator to change the output directory. The arguments after `--` go to the task script.

```bash
python tools/run_multiseed_summary.py --name rnn_adding \
  --script Compare_RNN/task/regression/adding_task.py --seeds 42 43 44 -- --run-mode sweep \
  --epochs 30 --scan-epochs 5 --batch-size 128 --hidden 128 --train-samples 8000 \
  --test-samples 2000 --seq-len 60 --gain-init scan
```

## ConvRNN Benchmarks

These tasks range from static-image refinement to classification of event-frame sequences.

### Fashion-MNIST

```bash
python Compare_CNN/task/classification/fashion_mnist.py --run-mode sweep --epochs 50 \
  --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 \
  --gain-init scan --plot-path runs/cnn_fashion_seed42
```

### Permuted MNIST

```bash
python Compare_CNN/task/classification/permute_mnist.py --run-mode sweep --epochs 50 \
  --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 \
  --gain-init scan --plot-path runs/cnn_permute_seed42
```

### DVS-Gesture

```bash
python Compare_CNN/task/classification/dvs_gesture.py --run-mode sweep --epochs 100 \
  --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 \
  --gesture-time-bins 20 --gesture-spatial-downsample 4 --gain-init scan \
  --plot-path runs/cnn_dvs_gesture_seed42
```

### DVS-CIFAR10

```bash
python Compare_CNN/task/classification/dvs_cifar10.py --run-mode sweep --epochs 50 \
  --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 \
  --dvs-time-bins 10 --dvs-spatial-downsample 4 --gain-init scan \
  --plot-path runs/cnn_dvs_cifar10_seed42
```

## SNN Benchmarks

These commands reproduce the COLA runs for N-MNIST, SHD, and DVS-Gesture. The benchmark tables also include baselines reported in the literature. The commands below use test performance to select the gain wherever they pass `--scan-selection test`.

### N-MNIST / RLIF

```bash
python Compare_SNN/task/classification/mnist.py --preset official_benchmark --model-type RLIF \
  --hidden-layers 1024,1024 --scan-selection test --gain-scan-strategy uniform \
  --gain-scan-min 0.5 --gain-scan-max 20.0 --gain-scan-points 25 --no-lyapunov-expand-grid \
  --input-gain-mode fixed --input-gain 40 --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only --data-root data --seed 42 \
  --output-dir runs/snn_nmnist_rlif_seed42
```

### N-MNIST / RadLIF

```bash
python Compare_SNN/task/classification/mnist.py --preset official_benchmark --model-type RadLIF \
  --hidden-layers 128,128 --scan-selection test --gain-scan-strategy uniform --gain-scan-min 0.5 \
  --gain-scan-max 20.0 --gain-scan-points 25 --no-lyapunov-expand-grid --input-gain-mode fixed \
  --input-gain 40 --lyapunov-mode voltage_only --lyapunov-selection-mode voltage_only \
  --data-root data --seed 42 --output-dir runs/snn_nmnist_radlif_seed42
```

### SHD / RLIF

```bash
python Compare_SNN/task/classification/shd.py --preset official_benchmark --model-type RLIF \
  --epochs 200 --hidden-layers 1024,1024 --run-mode sweep --scan-selection test --gain-init scan \
  --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 \
  --no-lyapunov-expand-grid --lyapunov-mode voltage_only --lyapunov-selection-mode voltage_only \
  --use-augm --data-root data/shd --seed 42 --output-dir runs/snn_shd_rlif_seed42
```

### SHD / RadLIF

```bash
python Compare_SNN/task/classification/shd.py --preset official_benchmark --model-type RadLIF \
  --epochs 200 --hidden-layers 1024,1024 --run-mode sweep --scan-selection test --gain-init scan \
  --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 \
  --no-lyapunov-expand-grid --lyapunov-mode voltage_only --lyapunov-selection-mode voltage_only \
  --use-augm --data-root data/shd --seed 42 --output-dir runs/snn_shd_radlif_seed42
```

### DVS-Gesture / EGRU

```bash
python Compare_SNN/task/classification/gesture_egru.py --preset official_benchmark \
  --scan-selection test --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 \
  --gain-scan-points 25 --no-lyapunov-expand-grid --augment-data --data-root data --seed 42 \
  --output-dir runs/snn_gesture_egru_seed42
```

### DVS-Gesture / RLIF

```bash
python Compare_SNN/task/classification/gesture.py --preset official_benchmark --model-type RLIF \
  --hidden-layers 1024,1024 --scan-selection test --gain-scan-strategy uniform \
  --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 --no-lyapunov-expand-grid \
  --augment-data --data-root data --seed 42 --output-dir runs/snn_gesture_rlif_seed42
```

### DVS-Gesture / RadLIF

```bash
python Compare_SNN/task/classification/gesture.py --preset official_benchmark \
  --model-type RadLIF --hidden-layers 1024,1024 --scan-selection test \
  --gain-scan-strategy uniform --gain-scan-min 0.5 --gain-scan-max 6.5 --gain-scan-points 25 \
  --no-lyapunov-expand-grid --augment-data --data-root data --seed 42 \
  --output-dir runs/snn_gesture_radlif_seed42
```

## Appendix Experiments

### LSTM Pilot

Use `--recurrent-cell lstm` on an RNN benchmark to compare COLA-LSTM with BPTT-LSTM. This example uses two-point initialization on Adding.

```bash
python Compare_RNN/task/regression/adding_task.py --run-mode unit --epochs 30 --scan-epochs 5 \
  --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 \
  --recurrent-cell lstm --gain-init two_point_logfit --plot-path runs/lstm_adding_seed42
```

### Direct Initialization

For a direct-initialization comparison, reuse the settings from the corresponding RNN or ConvRNN recipe. Replace the run mode and gain initializer with one of the following pairs and give each run its own `--plot-path` prefix.

| Method | Flags |
| --- | --- |
| Two-point Lyapunov estimate | `--run-mode unit --gain-init two_point_logfit` |
| Unit Lyapunov normalization | `--run-mode unit --gain-init unit_lyap` |

### EMA Sensitivity

These runs vary `rho_alpha` and `W_lambda` through `--cola-alpha-rho` and `--cola-lambda-window`.

```bash
python Compare_RNN/task/classification/row_mnist.py --run-mode sweep --epochs 50 --scan-epochs 5 \
  --batch-size 64 --hidden 128 --gain-init scan --cola-alpha-rho 0.99 --cola-lambda-window 25 \
  --plot-path runs/ema_row_mnist_rho099_w25

python Compare_RNN/task/lm/ptb_char.py --run-mode sweep --epochs 50 --scan-epochs 5 \
  --batch-size 64 --hidden 128 --ptb-block-size 80 --ptb-steps-per-epoch 300 --ptb-val-steps 60 \
  --gain-init scan --cola-alpha-rho 0.99 --cola-lambda-window 25 \
  --plot-path runs/ema_ptb_rho099_w25

python Compare_RNN/task/lm/wikitext2_char.py --run-mode sweep --epochs 50 --scan-epochs 5 \
  --batch-size 64 --hidden 128 --ptb-block-size 80 --ptb-steps-per-epoch 200 --ptb-val-steps 60 \
  --gain-init scan --cola-alpha-rho 0.99 --cola-lambda-window 25 \
  --plot-path runs/ema_wt2_rho099_w25
```

### Learning Curves and Update-Cost Profiling

RNN and ConvRNN update-cost profiling is enabled by default. Set `OLL_PROFILE_UPDATE_COST=0` in your environment to disable it. The summary JSON records parameter counts, available FLOP estimates, and measured memory deltas. Use the multi-seed launcher to aggregate these fields across runs.

### Matched BPTT Comparison

Set `COLA_METHODS=BPTT,COLA` in your shell to select both methods. In PowerShell, set `$env:COLA_METHODS = 'BPTT,COLA'` before running the Python command. Use the task recipe to match the data split, model size, and training budget. The following command runs the comparison on Adding. The same method filter can be applied to Lorenz image and PTB-Char.

```bash
export COLA_METHODS=BPTT,COLA
python Compare_RNN/task/regression/adding_task.py --run-mode sweep --epochs 30 --scan-epochs 5 \
  --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 \
  --gain-init scan --plot-path runs/tuned_bptt_adding
unset COLA_METHODS
```

### Long-Horizon Gesture Stress

The runner covers LSTM with BPTT, ASRNN with BPTT and COLA, and LTC-SNN with BPTT, TBPTT-1, and COLA. It selects the COLA gain by test accuracy by default and builds or reuses event-frame caches through [gesture_frame_stress.py](../Compare_SNN/task/classification/gesture_frame_stress.py).

```bash
python Compare_SNN/task/classification/gesture_frame_stress_paper_family.py --epochs 30 \
  --batch-size 64 --frame-lengths 20,50,100,200,500,1000 --trainers BPTT,TBPTT-1,COLA \
  --model-families LSTM,ASRNN,LTC-SNN --data-root data --output-dir runs/gesture_frame_stress
```

## Hypothesis Validation

| Stage | What it does | Code |
| --- | --- | --- |
| 1 | Measures local-credit alignment on controlled low-rank and IID teaching signals | [threshold sweep](../hypothesis_validation/stage1/threshold_sweep.py) |
| 2 | Exports task checkpoints and supplies replay utilities for offline analysis | [export](../hypothesis_validation/stage2/export_utils.py) and [replay](../hypothesis_validation/stage2/replay_core.py) |
| 3 | Measures gain bands, spatial structure, and temporal stability in controlled scenarios | [lambda diagnostics](../hypothesis_validation/stage3/lambda_temporal_diagnostics.py) |
| 4 | Tests fast-target periodic tasks and local-credit models | [reviewer suite](../hypothesis_validation/stage4/periodic_reviewer_suite.py), [period-3 suite](../hypothesis_validation/stage4/period3_ar1_task_suite.py), and [trace models](../hypothesis_validation/stage4/trace_models.py) |

### Stage 1 Controlled Probes

```bash
python hypothesis_validation/stage1/threshold_sweep.py --hidden-size 128 --batch-size 16 \
  --time-steps 700 --burnin-steps 100 --fit-burnin-steps 100 --seed-start 120 --seed-end 140 \
  --low-rank-rank 1 --low-rank-frac 0.95 --out-dir runs/probe_lowrank --overwrite

python hypothesis_validation/stage1/threshold_sweep.py --hidden-size 128 --batch-size 16 \
  --time-steps 700 --burnin-steps 100 --fit-burnin-steps 100 --seed-start 120 --seed-end 140 \
  --low-rank-rank 1 --low-rank-frac 0.0 --out-dir runs/probe_iid --overwrite
```

### Stage 2 Task Checkpoint Export

The export command writes manifests and checkpoints at the requested training percentages under `--next4-root`. Replay utilities load those artifacts for analysis.

```bash
python Compare_RNN/task/regression/adding_task.py --run-mode sweep --epochs 30 --scan-epochs 5 \
  --batch-size 128 --hidden 128 --train-samples 8000 --test-samples 2000 --seq-len 60 \
  --gain-init scan --next4-root runs/next4 --next4-experiment adding --next4-variant seed42 \
  --next4-phase main --next4-checkpoints 0,10,25,50,75,100 --plot-path runs/next4_adding_seed42
```

### Stage 3 Controlled Diagnostics

This standalone command runs synthetic low-rank and IID scenarios and writes metrics and figures to its output directory.

```bash
python hypothesis_validation/stage3/lambda_temporal_diagnostics.py --scenarios low_rank,iid \
  --out-dir runs/stage3_diagnostics
```

### Stage 4 Fast-Target Stress Tests

```bash
python hypothesis_validation/stage4/periodic_reviewer_suite.py \
  --tasks p3_cosine_mixed,p4_cosine_mixed,p5_cosine_mixed --epochs 16 --warm-start-epochs 8 \
  --scan-epochs 3 --batch-size 32 --hidden 64 --train-samples 512 --test-samples 128 \
  --seq-len 32 --out-dir runs/fast_targets
```

The Stage 4 runners share sequence-generation and analysis helpers. [Shared Stage 4 code](../hypothesis_validation/stage4/common.py)
