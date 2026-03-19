# Compare_CNN/task/regression：回归任务运行命令

以下命令均从仓库根目录运行：`python Compare_CNN/task/regression/<script>.py ...`

## 论文对齐范围（`main.tex`）

`main.tex` 当前没有单独报告 CNN / ConvRNN 回归任务，因此这里没有需要对齐的 paper acc / MSE，也没有对应的 Lyapunov 扫描图。

当前目录里的 `movie_clip.py` 仍然保留，作为辅助回归任务使用，但它不属于 `main.tex` 当前 CNN 主表范围。

## Movie clip replay（合成视频片段回放预测）

注意：`--seq-len` 必须是 `--base-frames` 的整数倍。

- 快速 smoke
  - `python Compare_CNN/task/regression/movie_clip.py --epochs 1 --scan-epochs 1 --train-samples 2 --test-samples 1 --seq-len 60 --base-frames 20 --frame-h 40 --frame-w 46 --channels 1 --batch-size 1 --no-plot`
- 正常跑（默认 TBPTT）
  - `python Compare_CNN/task/regression/movie_clip.py --epochs 8 --scan-epochs 2 --train-samples 2 --test-samples 1 --seq-len 120 --base-frames 40 --frame-h 80 --frame-w 92 --channels 3 --bptt-mode tbptt --bptt-steps 30 --seed 42 --plot-path plots/cnn_movie_clip`
