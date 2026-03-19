# Compare_CNN/task/classification: classification task commands

Run every command from the repository root:
`python Compare_CNN/task/classification/<script>.py ...`

## Paper-alignment scope (`main.tex`)

Only the following four ConvRNN / CNN classification tasks need to stay aligned with the current `main.tex` benchmark table. The Lyapunov sweep figures also cover exactly these four tasks:

| Task | COLA metric in `main.tex` | Standard run command | Lyapunov sweep |
| --- | --- | --- | --- |
| Fashion-MNIST | `0.8367` Acc | `python Compare_CNN/task/classification/fashion_mnist.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --seed 42 --plot-path plots/cnn_fashion_mnist` | Keep it, matching `figs/cnn_fashion_mnist_scan_lyapunov.png` |
| Permuted MNIST | `0.9188` Acc | `python Compare_CNN/task/classification/permute_mnist.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --seed 42 --permute-seed 1234 --plot-path plots/cnn_permute_mnist` | Keep it, matching `figs/cnn_permute_mnist_scan_lyapunov.png` |
| DVS-Gesture | `0.6174` Acc | `python Compare_CNN/task/classification/dvs_gesture.py --epochs 100 --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 --seed 42 --gesture-root data/dvs_gesture --gesture-time-bins 20 --gesture-spatial-downsample 4 --gesture-npz data/dvs_gesture/dvs_gesture_ds4.npz --plot-path plots/cnn_dvs_gesture` | Keep it, matching `figs/cnn_dvs_gesture_scan_lyapunov.png` |
| DVS-CIFAR10 | `0.4440` Acc | `python Compare_CNN/task/classification/dvs_cifar10.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 --seed 42 --dvs-root data/dvs_cifar10 --dvs-time-bins 10 --dvs-spatial-downsample 4 --dvs-npz data/dvs_cifar10/dvs_cifar10_ds4.npz --plot-path plots/cnn_dvs_cifar10` | Keep it, matching `figs/cnn_dvs_cifar10_scan_lyapunov.png` |

The remaining scripts (`row_mnist.py`, `pixel_mnist.py`, `seq_cifar10.py`, `fptt_only_mnist.py`) stay documented below, but they are not part of the current `main.tex` ConvRNN accuracy alignment scope.

## Common arguments

- `--epochs/--scan-epochs/--seed`
- `--batch-size/--hidden`
- `--enc-channels`: encoder channel list (string such as `16,32`)
- `--steps`: ConvRNN unroll length
- `--kernel-size`: convolution kernel size
- `--train-encoder/--freeze-encoder`: whether the encoder is trained
- `--train-limit/--test-limit`: dataset subsampling for smoke tests
- `--time-weighting {none,final,late}`
- `--step-labels {final,fptt}`
- `--tbptt-short/--tbptt-long`
- `--no-eprop` / `--no-plot` / `--plot-path`

## MNIST (static image): Row alias

- Quick smoke test
  - `python Compare_CNN/task/classification/row_mnist.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_CNN/task/classification/row_mnist.py --epochs 40 --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --seed 42 --plot-path plots/cnn_row_mnist`

## MNIST (static image): Pixel alias

- Quick smoke test
  - `python Compare_CNN/task/classification/pixel_mnist.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_CNN/task/classification/pixel_mnist.py --epochs 30 --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --seed 42 --plot-path plots/cnn_pixel_mnist`

## Permuted MNIST (static image)

- Quick smoke test
  - `python Compare_CNN/task/classification/permute_mnist.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --permute-seed 1234 --no-plot`
- Standard run
  - `python Compare_CNN/task/classification/permute_mnist.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --seed 42 --permute-seed 1234 --plot-path plots/cnn_permute_mnist`

## Fashion MNIST (static image)

- Quick smoke test
  - `python Compare_CNN/task/classification/fashion_mnist.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_CNN/task/classification/fashion_mnist.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --seed 42 --plot-path plots/cnn_fashion_mnist`

## CIFAR-10 (static image)

- Quick smoke test
  - `python Compare_CNN/task/classification/seq_cifar10.py --epochs 1 --scan-epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run
  - `python Compare_CNN/task/classification/seq_cifar10.py --epochs 30 --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 --seed 42 --plot-path plots/cnn_seq_cifar10`

## DVS-CIFAR10 (event frames)

Use `--dvs-root` for raw data or `--dvs-npz` for a preprocessed `.npz`.

- Note: full-resolution DVS-CIFAR10 (`128x128`, `time_bins=10`, `polarity=2`) needs about `11 GiB` just for `x_train` in `float32`, so a `16 GB` machine can OOM easily.
- Recommended: use `--dvs-spatial-downsample 4` (`32x32`) plus a dedicated cache such as `--dvs-npz data/dvs_cifar10/dvs_cifar10_ds4.npz`.

- Quick smoke test (once the data is ready)
  - `python Compare_CNN/task/classification/dvs_cifar10.py --epochs 1 --scan-epochs 1 --train-limit 128 --test-limit 64 --dvs-root data/dvs_cifar10 --dvs-time-bins 10 --dvs-spatial-downsample 4 --dvs-npz data/dvs_cifar10/dvs_cifar10_ds4.npz --no-plot`
- Standard run
  - `python Compare_CNN/task/classification/dvs_cifar10.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 --seed 42 --dvs-root data/dvs_cifar10 --dvs-time-bins 10 --dvs-spatial-downsample 4 --dvs-npz data/dvs_cifar10/dvs_cifar10_ds4.npz --plot-path plots/cnn_dvs_cifar10`

## DVS-Gesture (event frames)

Use `--gesture-root` for raw data or `--gesture-npz` for a preprocessed `.npz`.

- Tip: if memory is tight, use `--gesture-spatial-downsample 4` (`32x32`) and / or reduce `--gesture-time-bins`.

- Quick smoke test (once the data is ready)
  - `python Compare_CNN/task/classification/dvs_gesture.py --epochs 1 --scan-epochs 1 --train-limit 64 --test-limit 32 --gesture-root data/dvs_gesture --gesture-time-bins 20 --gesture-spatial-downsample 4 --gesture-npz data/dvs_gesture/dvs_gesture_ds4.npz --no-plot`
- Standard run
  - `python Compare_CNN/task/classification/dvs_gesture.py --epochs 100 --scan-epochs 5 --batch-size 64 --hidden 256 --enc-channels 32,64 --steps 12 --kernel-size 3 --seed 42 --gesture-root data/dvs_gesture --gesture-time-bins 20 --gesture-spatial-downsample 4 --gesture-npz data/dvs_gesture/dvs_gesture_ds4.npz --plot-path plots/cnn_dvs_gesture`

## Single-method reference: Strict FPTT-only (Row MNIST)

- Quick smoke test
  - `python Compare_CNN/task/classification/fptt_only_mnist.py --epochs 1 --train-limit 1024 --test-limit 256 --no-plot`
- Standard run (fixed-gain FPTT reference)
  - `python Compare_CNN/task/classification/fptt_only_mnist.py --epochs 40 --batch-size 64 --hidden 128 --enc-channels 16,32 --steps 12 --kernel-size 3 --seed 42 --gain 1.986 --parts 10 --clip 1.0 --alpha 0.1 --beta 0.5 --rho 0.0 --lmbda 1.0 --oracle-momentum 1.0 --warmup-epochs 20 --plot-path plots/cnn_row_mnist_fptt_only`
