# Compare_RNN/task/regression：回归任务运行命令

以下命令均从仓库根目录运行：`python Compare_RNN/task/regression/<script>.py ...`

## 论文对齐范围（`main.tex`）

RNN 回归 / rollout 里，当前只需要和 `main.tex` 主表对齐下面 2 个任务：

| 任务 | `main.tex` 的 COLA 指标 | 正常运行指令 | Lyapunov 扫描 |
| --- | --- | --- | --- |
| Adding task | `0.0792` MSE | `python Compare_RNN/task/regression/adding_task.py --epochs 30 --scan-epochs 5 --train-samples 8000 --test-samples 2000 --seq-len 60 --batch-size 128 --seed 42 --plot-path plots/rnn_adding_task` | 保留，对应 `figs/rnn_adding_task_scan_lyapunov.png` |
| Lorenz images | `0.0050` rollout MSE | `python Compare_RNN/task/regression/lorenz_image.py --epochs 30 --scan-epochs 5 --train-samples 10000 --test-samples 1000 --seq-len 30 --frame-h 16 --frame-w 16 --seed 42 --plot-path plots/rnn_lorenz_image` | 保留，对应 `figs/rnn_lorenz_image_scan_lyapunov.png` |

下面其余脚本的命令继续保留，但它们不属于 `main.tex` 当前 RNN 主表的回归 / rollout 对齐范围。

## 通用参数（大多数脚本都有）

- `--epochs/--scan-epochs/--seed`：训练轮数 / 扫描轮数 / 随机种子
- `--train-samples/--test-samples/--seq-len`：数据规模与序列长度（便于 smoke）
- `--no-eprop`：跳过 E-Prop
- `--no-plot`：关闭绘图与结果写盘
- `--plot-path`：指定输出目录

## Adding task（序列累加）

- 快速 smoke
  - `python Compare_RNN/task/regression/adding_task.py --epochs 1 --scan-epochs 1 --train-samples 256 --test-samples 64 --seq-len 20 --batch-size 32 --no-plot`
- 正常跑
  - `python Compare_RNN/task/regression/adding_task.py --epochs 30 --scan-epochs 5 --train-samples 8000 --test-samples 2000 --seq-len 60 --batch-size 128 --seed 42 --plot-path plots/rnn_adding_task`

## Lorenz attractor（混沌系统预测）

该脚本支持 `--bptt-mode {full,tbptt}` 与 `--bptt-steps` 控制 BPTT / TBPTT 对照。

- 快速 smoke
  - `python Compare_RNN/task/regression/lorenz_attractor.py --epochs 1 --scan-epochs 1 --train-samples 64 --test-samples 16 --seq-len 200 --warmup 50 --pred-horizon 3 --batch-size 16 --no-plot`
- 正常跑（默认 TBPTT）
  - `python Compare_RNN/task/regression/lorenz_attractor.py --epochs 35 --scan-epochs 5 --train-samples 2000 --test-samples 400 --seq-len 1000 --warmup 1000 --pred-horizon 3 --bptt-mode tbptt --bptt-steps 50 --seed 42 --plot-path plots/rnn_lorenz_attractor`

## Lorenz attractor（Local Rule 单独脚本）

该脚本只训练 Local Rule（不跑扫描 / 多方法对比），适合单独做可视化预测。

- 快速 smoke（建议加 `--no-plot`）
  - `python Compare_RNN/task/regression/lorenz_attractor_localrule.py --epochs 1 --train-samples 64 --test-samples 16 --seq-len 200 --warmup 50 --batch-size 16 --no-plot`
- 正常跑
  - `python Compare_RNN/task/regression/lorenz_attractor_localrule.py --epochs 100 --train-samples 4000 --test-samples 400 --seq-len 1000 --warmup 1000 --batch-size 64 --seed 42 --plot-path plots/rnn_lorenz_attractor_localrule`

## Lorenz image（把 Lorenz 轨迹映射为图像序列）

- 快速 smoke
  - `python Compare_RNN/task/regression/lorenz_image.py --epochs 1 --scan-epochs 1 --train-samples 128 --test-samples 32 --seq-len 10 --frame-h 16 --frame-w 16 --warmup 20 --batch-size 16 --no-plot`
- 正常跑
  - `python Compare_RNN/task/regression/lorenz_image.py --epochs 30 --scan-epochs 5 --train-samples 10000 --test-samples 1000 --seq-len 30 --frame-h 16 --frame-w 16 --seed 42 --plot-path plots/rnn_lorenz_image`

## Movie prediction（合成波纹视频双预测步长）

- 快速 smoke
  - `python Compare_RNN/task/regression/movie_prediction.py --epochs 1 --scan-epochs 1 --train-samples 64 --test-samples 16 --seq-len 10 --frame-h 20 --frame-w 20 --batch-size 16 --no-plot`
- 正常跑
  - `python Compare_RNN/task/regression/movie_prediction.py --epochs 25 --scan-epochs 5 --train-samples 1000 --test-samples 200 --seq-len 30 --frame-h 20 --frame-w 20 --seed 42 --plot-path plots/rnn_movie_prediction`

## Movie clip replay（合成视频片段回放预测）

注意：`--seq-len` 必须是 `--base-frames` 的整数倍。

- 快速 smoke
  - `python Compare_RNN/task/regression/movie_clip.py --epochs 1 --scan-epochs 1 --train-samples 2 --test-samples 1 --seq-len 60 --base-frames 20 --frame-h 40 --frame-w 46 --channels 1 --batch-size 1 --no-plot`
- 正常跑（默认 TBPTT）
  - `python Compare_RNN/task/regression/movie_clip.py --epochs 20 --scan-epochs 5 --train-samples 4 --test-samples 2 --seq-len 500 --base-frames 100 --frame-h 80 --frame-w 92 --channels 3 --bptt-mode tbptt --bptt-steps 30 --seed 42 --plot-path plots/rnn_movie_clip`

## Ready-Set-Go（定时 / 节拍类任务）

- 快速 smoke
  - `python Compare_RNN/task/regression/ready_set_go.py --epochs 1 --scan-epochs 1 --train-samples 256 --test-samples 64 --seq-len 30 --batch-size 32 --no-plot`
- 正常跑
  - `python Compare_RNN/task/regression/ready_set_go.py --epochs 40 --scan-epochs 5 --train-samples 4000 --test-samples 800 --seq-len 40 --seed 42 --plot-path plots/rnn_ready_set_go`
