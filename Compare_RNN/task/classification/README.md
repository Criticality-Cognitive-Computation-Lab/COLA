# Compare_RNN/task/classification: classification task commands

Run every command from the repository root:
`python Compare_RNN/task/classification/<script>.py ...`

## Paper-alignment scope (`main.tex`)

Only the following three RNN classification tasks need to stay aligned with the current `main.tex` benchmark table:

| Task | COLA metric in `main.tex` | Standard run command | Lyapunov sweep |
| --- | --- | --- | --- |
| Row-sequential MNIST | `0.9566` Acc | `python Compare_RNN/task/classification/row_mnist.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --plot-path plots/rnn_row_mnist` | Keep it, matching `figs/rnn_row_mnist_scan_lyapunov.png` |
| Row-sequential CIFAR-10 | `0.4404` Acc | `python Compare_RNN/task/classification/row_cifar10.py --epochs 100 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --plot-path plots/rnn_row_cifar10` | No dedicated sweep figure in `main.tex` |
| UCI HAR | `0.8967` Acc | `python Compare_RNN/task/classification/uci_har.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --plot-path plots/rnn_uci_har` | Keep it, matching `figs/rnn_uci_har_scan_lyapunov.png` |

The remaining scripts stay documented below for completeness, but they are not part of the current `main.tex` RNN classification accuracy alignment scope.

## Common arguments

- `--epochs`: Stage-2 training epochs
- `--scan-epochs`: Stage-1 gain-scan epochs
- `--seed`: random seed
- `--train-limit/--test-limit`: dataset subsampling for smoke tests
- `--time-weighting {none,final,late}`: temporal loss weighting
- `--step-labels {final,fptt}`: whether to use FPTT surrogate soft labels (`final` = supervise only the last step)
- `--tbptt-short/--tbptt-long`: TBPTT truncation lengths
- `--no-eprop`: skip E-Prop
- `--no-plot`: disable plots and result dumps
- `--plot-path`: output directory for `*_summary.csv/json` and plots

---

## Performance measurement (time / memory / FLOPs)

If you need a single, consistent `time + memory + FLOPs` measurement setup across training rules on the same model/data, use the in-repo tooling:

- Docs: `tools/README.md`
- One-shot script (UCI HAR cost sweep): `tools/profile_uci_har_cost_sweep.py`

Typical usage (GPU + Nsight Compute `ncu` required):

```powershell
python tools/profile_uci_har_cost_sweep.py --device cuda --flops-mode ncu --out-dir plots/uci_har_cost_sweep  # if ERR_NVGPUCTRPERM, use --flops-mode torch
```

## MNIST: Row-sequential (28 steps)

- Quick smoke test
  - `python Compare_RNN/task/classification/row_mnist.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/row_mnist.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --plot-path plots/rnn_row_mnist`

## MNIST: Pixel (784 steps)

- Quick smoke test
  - `python Compare_RNN/task/classification/pixel_mnist.py --epochs 1 --scan-epochs 1 --train-limit 512 --test-limit 128 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/pixel_mnist.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 256 --seed 42 --plot-path plots/rnn_pixel_mnist`

- Alias script (same setup)
  - `python Compare_RNN/task/classification/pixelmnist.py --epochs 20 --scan-epochs 5 --batch-size 64 --hidden 256 --seed 42 --plot-path plots/rnn_pixelmnist`

## MNIST: Permuted Pixel

- Quick smoke test
  - `python Compare_RNN/task/classification/permute_mnist.py --epochs 1 --scan-epochs 1 --train-limit 512 --test-limit 128 --permute-seed 1234 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/permute_mnist.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 256 --seed 42 --permute-seed 1234 --plot-path plots/rnn_permute_mnist`

## CIFAR-10: Row-sequential

- Quick smoke test
  - `python Compare_RNN/task/classification/row_cifar10.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/row_cifar10.py --epochs 100 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --plot-path plots/rnn_row_cifar10`

## CIFAR-10: Sequential (serialized pixels / patches; see script details)

- Quick smoke test
  - `python Compare_RNN/task/classification/seq_cifar10.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/seq_cifar10.py --epochs 100 --scan-epochs 5 --batch-size 64 --hidden 256 --seed 42 --plot-path plots/rnn_seq_cifar10`

## Pixel CIFAR-10

- Quick smoke test
  - `python Compare_RNN/task/classification/pixelcifar10.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/pixelcifar10.py --epochs 100 --scan-epochs 5 --batch-size 64 --hidden 256 --seed 42 --plot-path plots/rnn_pixelcifar10`

> Difference: `seq_cifar10.py` uses 3-D RGB inputs per step for `1024` steps; `pixelcifar10.py` flattens the RGB stream to `1` value per step for `3072` steps.

## DVS-CIFAR10 (event-frame sequence)

This task needs event data, either via `--dvs-root` or a preprocessed `.npz` through `--dvs-npz`.

- Quick smoke test (once the data is ready)
  - `python Compare_RNN/task/classification/dvs_cifar10.py --epochs 1 --scan-epochs 1 --train-limit 128 --test-limit 64 --dvs-root <PATH_TO_DVS_CIFAR10> --dvs-time-bins 10 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/dvs_cifar10.py --epochs 150 --scan-epochs 10 --batch-size 64 --hidden 192 --seed 42 --dvs-root <PATH_TO_DVS_CIFAR10> --plot-path plots/rnn_dvs_cifar10`

## SHD (Spiking Heidelberg Digits)

Use `--shd-root` or `--shd-npz` to point to the dataset.

- Quick smoke test
  - `python Compare_RNN/task/classification/shd.py --epochs 1 --scan-epochs 1 --train-limit 256 --test-limit 128 --shd-root <PATH_TO_SHD> --shd-time-bins 100 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/shd.py --epochs 80 --scan-epochs 10 --batch-size 64 --hidden 256 --seed 42 --shd-root <PATH_TO_SHD> --plot-path plots/rnn_shd`

## UCI HAR (Human Activity Recognition)

You can set the dataset path with `--har-root/--har-npz`; depending on `sequence_utils.py`, the script may also download/cache it on first use.

- Quick smoke test
  - `python Compare_RNN/task/classification/uci_har.py --epochs 1 --scan-epochs 1 --train-limit 512 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_RNN/task/classification/uci_har.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --plot-path plots/rnn_uci_har`

## Single-method comparison scripts

### BPTT-only (Row MNIST)

- Quick smoke test
  - `python Compare_RNN/task/classification/row_mnist_bptt_only.py --epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run (fixed-gain BPTT reference)
  - `python Compare_RNN/task/classification/row_mnist_bptt_only.py --epochs 40 --batch-size 64 --hidden 128 --seed 42 --gain 0.533 --plot-path plots/rnn_row_mnist_bptt_only`

### Strict FPTT-only (Row MNIST)

- Quick smoke test
  - `python Compare_RNN/task/classification/fptt_only_mnist.py --epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run (fixed-gain FPTT reference)
  - `python Compare_RNN/task/classification/fptt_only_mnist.py --epochs 40 --batch-size 64 --hidden 128 --seed 42 --gain 0.533 --parts 10 --clip 1.0 --alpha 0.1 --beta 0.5 --rho 0.0 --lmbda 1.0 --oracle-momentum 1.0 --warmup-epochs 20 --plot-path plots/rnn_row_mnist_fptt_only`
