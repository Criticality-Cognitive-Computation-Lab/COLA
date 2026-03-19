# Compare_CNN/task/regression: regression task commands

Run every command from the repository root:
`python Compare_CNN/task/regression/<script>.py ...`

## Paper-alignment scope (`main.tex`)

The current `main.tex` does not report any dedicated CNN / ConvRNN regression task, so there is no paper-alignment accuracy / MSE target here and no matching Lyapunov sweep figure.

`movie_clip.py` is still kept as an auxiliary regression task, but it is outside the current `main.tex` CNN benchmark scope.

## Movie clip replay (synthetic video clip replay prediction)

Note: `--seq-len` must be an integer multiple of `--base-frames`.

- Quick smoke test
  - `python Compare_CNN/task/regression/movie_clip.py --epochs 1 --scan-epochs 1 --train-samples 2 --test-samples 1 --seq-len 60 --base-frames 20 --frame-h 40 --frame-w 46 --channels 1 --batch-size 1 --no-plot`
- Standard run (default TBPTT path)
  - `python Compare_CNN/task/regression/movie_clip.py --epochs 8 --scan-epochs 2 --train-samples 2 --test-samples 1 --seq-len 120 --base-frames 40 --frame-h 80 --frame-w 92 --channels 3 --bptt-mode tbptt --bptt-steps 30 --seed 42 --plot-path plots/cnn_movie_clip`
