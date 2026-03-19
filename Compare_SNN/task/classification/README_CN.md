# Compare_SNN AutoDL 运行手册

优先使用这里已经由本地实际跑通过的 AutoDL 命令；仍未补齐的 benchmark 缺口会在备注中明确指出。

## 覆盖范围

本运行手册覆盖：

- `SHD` `RLIF`
- `SHD` `RadLIF`
- `N-MNIST` `RLIF`
- `N-MNIST` `RadLIF`
- `DVS Gesture` `RLIF`
- `DVS Gesture` `RadLIF`
- `DVS Gesture` `EGRU+CNN`

## 结果对齐（`snn_result.md`）

在 SNN 精度对齐里，仅覆盖 `snn_result.md` 中出现的三个任务：`SHD`、`N-MNIST` 和 `Gesture`。

| `snn_result.md` 中的任务 | 报告中的 CoLA 条目 | 精度 |
| --- | --- | --- |
| `N-MNIST` | `RLIF` | `98.54%` |
| `N-MNIST` | `RadLIF` | `93.17%` |
| `SHD` | `RLIF` | `94.32%` |
| `SHD` | `RadLIF` | `95.45%` |
| `Gesture` | `EGRU+CNN` | `97.29%` |

下面仍然保留了 `Gesture RLIF/RadLIF` 的命令，因为它们对 Lyapunov 与结果对齐诊断依然有用；但在 `snn_result.md` 面向论文展示的 `Gesture` CoLA 行中，应以 `EGRU+CNN` 条目为准。

## AutoDL 环境准备

在以下目录执行：

```bash
cd /root/autodl-tmp/task
```

通用准备步骤：

```bash
if [ -f /root/autodl-tmp/.venv/bin/activate ]; then
  source /root/autodl-tmp/.venv/bin/activate
fi

mkdir -p /root/autodl-tmp/runs/table_cmp

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export SHD_DATA_ROOT=/root/autodl-tmp/Compare_SNN/braintrace-shd-experiments-main/data
export SNN_DATA_ROOT=/root/autodl-tmp/data
export GESTURE_ARCHIVE_ROOT="/root/autodl-tmp/data/DVS  Gesture dataset"

if [ ! -e "$SNN_DATA_ROOT/DVSGesture" ]; then
  ln -s "$GESTURE_ARCHIVE_ROOT" "$SNN_DATA_ROOT/DVSGesture"
fi

python - <<'PY'
import torch
print("cuda_available =", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device =", torch.cuda.get_device_name(0))
PY
```

如果输出 `cuda_available = False`，先停止并修好 GPU 环境。

## 完整命令

### SHD RLIF

```bash
python classification/shd.py \
  --preset official_benchmark \
  --model-type RLIF \
  --epochs 200 \
  --hidden-layers 1024,1024 \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 6.5 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --use-augm \
  --augm-template shift_blend \
  --aug-random-shift 40 \
  --aug-random-dilate-min 0.95 \
  --aug-random-dilate-max 1.2 \
  --aug-id-jitter-sigma 4 \
  --aug-blend-probs 0.33,0.33,0.33 \
  --aug-target-size 18000 \
  --aug-step-freq 5 \
  --data-root "$SHD_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/shd_rlif
```

### SHD RadLIF

```bash
python classification/shd.py \
  --preset official_benchmark \
  --model-type RadLIF \
  --epochs 200 \
  --hidden-layers 1024,1024 \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 6.5 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --use-augm \
  --augm-template shift_blend \
  --aug-random-shift 40 \
  --aug-random-dilate-min 0.95 \
  --aug-random-dilate-max 1.2 \
  --aug-id-jitter-sigma 4 \
  --aug-blend-probs 0.33,0.33,0.33 \
  --aug-target-size 18000 \
  --aug-step-freq 5 \
  --data-root "$SHD_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/shd_radlif
```

### N-MNIST RLIF

```bash
python classification/mnist.py \
  --preset official_benchmark \
  --model-type RLIF \
  --hidden-layers 1024,1024 \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 20.0 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --input-gain-mode fixed \
  --input-gain 40 \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/nmnist_rlif
```

### N-MNIST RadLIF

```bash
python classification/mnist.py \
  --preset official_benchmark \
  --model-type RadLIF \
  --hidden-layers 128,128 \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 20.0 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --input-gain-mode fixed \
  --input-gain 40 \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/nmnist_radlif
```

### N-MNIST RadLIF（`nmnistv2` 数据协议对齐）

这个变体唯一的变化是关闭 `first_saccade_only`，从而让数据协议与上游 `nmnistv2` 缓存族保持一致：

```bash
python classification/mnist.py \
  --preset official_benchmark \
  --model-type RadLIF \
  --all-saccades \
  --hidden-layers 128,128 \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 20.0 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --input-gain-mode fixed \
  --input-gain 40 \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/nmnistv2_radlif
```

### N-MNIST RLIF（`nmnistv2` 数据协议对齐）

这个变体唯一的变化是关闭 `first_saccade_only`，从而让数据协议与上游 `nmnistv2` 缓存族保持一致：

```bash
python classification/mnist.py \
  --preset official_benchmark \
  --model-type RLIF \
  --all-saccades \
  --hidden-layers 1024,1024 \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 20.0 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --input-gain-mode fixed \
  --input-gain 40 \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/nmnistv2_rlif
```

### DVS Gesture RLIF

```bash
python classification/gesture.py \
  --preset official_benchmark \
  --model-type RLIF \
  --epochs 500 \
  --hidden-layers 1024,1024 \
  --batch-size 128 \
  --surrogate boxcar \
  --state-init zero \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 20.0 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --input-gain-mode fixed \
  --input-gain 40 \
  --data-protocol gesturev2 \
  --augment-data \
  --max-grad-norm 5.0 \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/gesture_rlif_3.18-1024
```

### DVS Gesture RLIF（官方 `gesture` MLP 路径）

```bash
python classification/gesture.py \
  --preset official_gesture_mlp \
  --model-type RLIF \
  --hidden-layers 128,128 \
  --data-protocol gesture \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 6.5 \
  --gain-scan-points 25 \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --scan-selection test \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/gesture_rlif_mlp
```

### DVS Gesture RadLIF

```bash
python classification/gesture.py \
  --preset official_benchmark \
  --model-type RadLIF \
  --epochs 500 \
  --hidden-layers 1024,1024 \
  --batch-size 128 \
  --surrogate boxcar \
  --state-init zero \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 20.0 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --input-gain-mode fixed \
  --input-gain 40 \
  --data-protocol gesturev2 \
  --augment-data \
  --max-grad-norm 5.0 \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/gesture_radlif-3.18-1024
```

### Gesture EGRU（当前扫描在 `g~=2.58` 附近穿过）

```bash
python classification/gesture_egru.py \
  --preset official_benchmark \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 6.5 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --augment-data \
  --data-root "$SNN_DATA_ROOT" \
  --seed 1 \
  --output-dir /root/autodl-tmp/runs/table_cmp/gesture_egru
```

## 输出文件

每次运行都会写出：

- `*_metrics.json`
- 启用 `official-search` 时，会额外生成 `*_official_search_summary.json`
- 多随机种子运行时，会生成 `*_aggregate.json`

主汇总结果请以 aggregate JSON 为准。
