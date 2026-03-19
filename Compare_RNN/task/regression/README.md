# Compare_RNN/task/regression: regression task commands

Run every command from the repository root:
`python Compare_RNN/task/regression/<script>.py ...`

## Paper-alignment scope (`main.tex`)

Only the following two RNN regression / rollout tasks need to stay aligned with the current `main.tex` benchmark table:

| Task | COLA metric in `main.tex` | Standard run command | Lyapunov sweep |
| --- | --- | --- | --- |
| Adding task | `0.0792` MSE | `python Compare_RNN/task/regression/adding_task.py --epochs 30 --scan-epochs 5 --train-samples 8000 --test-samples 2000 --seq-len 60 --batch-size 128 --seed 42 --plot-path plots/rnn_adding_task` | Keep it, matching `figs/rnn_adding_task_scan_lyapunov.png` |
| Lorenz images | `0.0050` rollout MSE | `python Compare_RNN/task/regression/lorenz_image.py --epochs 30 --scan-epochs 5 --train-samples 10000 --test-samples 1000 --seq-len 30 --frame-h 16 --frame-w 16 --seed 42 --plot-path plots/rnn_lorenz_image` | Keep it, matching `figs/rnn_lorenz_image_scan_lyapunov.png` |

The remaining regression scripts stay documented below, but they are not part of the current `main.tex` RNN regression / rollout alignment scope.

## Common arguments

- `--epochs/--scan-epochs/--seed`: training epochs / scan epochs / random seed
- `--train-samples/--test-samples/--seq-len`: data size and sequence length
- `--no-eprop`: skip E-Prop
- `--no-plot`: disable plots and result dumps
- `--plot-path`: output directory

## Adding task

- Quick smoke test
  - `python Compare_RNN/task/regression/adding_task.py --epochs 1 --scan-epochs 1 --train-samples 256 --test-samples 64 --seq-len 20 --batch-size 32 --no-plot`
- Standard run
  - `python Compare_RNN/task/regression/adding_task.py --epochs 30 --scan-epochs 5 --train-samples 8000 --test-samples 2000 --seq-len 60 --batch-size 128 --seed 42 --plot-path plots/rnn_adding_task`

## Lorenz attractor

This script supports `--bptt-mode {full,tbptt}` and `--bptt-steps` for BPTT / TBPTT comparisons.

- Quick smoke test
  - `python Compare_RNN/task/regression/lorenz_attractor.py --epochs 1 --scan-epochs 1 --train-samples 64 --test-samples 16 --seq-len 200 --warmup 50 --pred-horizon 3 --batch-size 16 --no-plot`
- Standard run (default TBPTT path)
  - `python Compare_RNN/task/regression/lorenz_attractor.py --epochs 35 --scan-epochs 5 --train-samples 2000 --test-samples 400 --seq-len 1000 --warmup 1000 --pred-horizon 3 --bptt-mode tbptt --bptt-steps 50 --seed 42 --plot-path plots/rnn_lorenz_attractor`

## Lorenz attractor (Local Rule only)

This script trains only the Local Rule path and skips gain scans / multi-method comparisons, which makes it useful for standalone prediction visualizations.

- Quick smoke test (prefer `--no-plot`)
  - `python Compare_RNN/task/regression/lorenz_attractor_localrule.py --epochs 1 --train-samples 64 --test-samples 16 --seq-len 200 --warmup 50 --batch-size 16 --no-plot`
- Standard run
  - `python Compare_RNN/task/regression/lorenz_attractor_localrule.py --epochs 100 --train-samples 4000 --test-samples 400 --seq-len 1000 --warmup 1000 --batch-size 64 --seed 42 --plot-path plots/rnn_lorenz_attractor_localrule`

## Lorenz image (trajectory-to-image sequence)

- Quick smoke test
  - `python Compare_RNN/task/regression/lorenz_image.py --epochs 1 --scan-epochs 1 --train-samples 128 --test-samples 32 --seq-len 10 --frame-h 16 --frame-w 16 --warmup 20 --batch-size 16 --no-plot`
- Standard run
  - `python Compare_RNN/task/regression/lorenz_image.py --epochs 30 --scan-epochs 5 --train-samples 10000 --test-samples 1000 --seq-len 30 --frame-h 16 --frame-w 16 --seed 42 --plot-path plots/rnn_lorenz_image`

## Movie prediction (synthetic ripple video, dual horizon)

- Quick smoke test
  - `python Compare_RNN/task/regression/movie_prediction.py --epochs 1 --scan-epochs 1 --train-samples 64 --test-samples 16 --seq-len 10 --frame-h 20 --frame-w 20 --batch-size 16 --no-plot`
- Standard run
  - `python Compare_RNN/task/regression/movie_prediction.py --epochs 25 --scan-epochs 5 --train-samples 1000 --test-samples 200 --seq-len 30 --frame-h 20 --frame-w 20 --seed 42 --plot-path plots/rnn_movie_prediction`

## Movie clip replay (synthetic clip replay prediction)

Note: `--seq-len` must be an integer multiple of `--base-frames`.

- Quick smoke test
  - `python Compare_RNN/task/regression/movie_clip.py --epochs 1 --scan-epochs 1 --train-samples 2 --test-samples 1 --seq-len 60 --base-frames 20 --frame-h 40 --frame-w 46 --channels 1 --batch-size 1 --no-plot`
- Standard run (default TBPTT path)
  - `python Compare_RNN/task/regression/movie_clip.py --epochs 20 --scan-epochs 5 --train-samples 4 --test-samples 2 --seq-len 500 --base-frames 100 --frame-h 80 --frame-w 92 --channels 3 --bptt-mode tbptt --bptt-steps 30 --seed 42 --plot-path plots/rnn_movie_clip`

## Ready-Set-Go

- Quick smoke test
  - `python Compare_RNN/task/regression/ready_set_go.py --epochs 1 --scan-epochs 1 --train-samples 256 --test-samples 64 --seq-len 30 --batch-size 32 --no-plot`
- Standard run
  - `python Compare_RNN/task/regression/ready_set_go.py --epochs 40 --scan-epochs 5 --train-samples 4000 --test-samples 800 --seq-len 40 --seed 42 --plot-path plots/rnn_ready_set_go`
