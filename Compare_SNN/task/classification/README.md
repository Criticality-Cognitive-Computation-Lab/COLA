# Compare_SNN AutoDL Runbook

Prefer AutoDL commands that are backed by local runs here; unresolved benchmark gaps are called out explicitly in the notes.

## Scope

This runbook covers:

- `SHD` `RLIF`
- `SHD` `RadLIF`
- `N-MNIST` `RLIF`
- `N-MNIST` `RadLIF`
- `DVS Gesture` `RLIF`
- `DVS Gesture` `RadLIF`
- `DVS Gesture` `EGRU+CNN`

## Result Alignment (`snn_result.md`)

For SNN accuracy alignment, only the three tasks that appear in `snn_result.md` are in scope: `SHD`, `N-MNIST`, and `Gesture`.

| Task in `snn_result.md` | Reported CoLA entry | Accuracy |
| --- | --- | --- |
| `N-MNIST` | `RLIF` | `98.54%` |
| `N-MNIST` | `RadLIF` | `93.17%` |
| `SHD` | `RLIF` | `94.32%` |
| `SHD` | `RadLIF` | `95.45%` |
| `Gesture` | `EGRU+CNN` | `97.29%` |

The `Gesture RLIF/RadLIF` commands are still kept below because they remain useful for Lyapunov and alignment diagnostics, but the paper-facing CoLA row for `Gesture` in `snn_result.md` is the `EGRU+CNN` entry.

## AutoDL Setup

Run from:

```bash
cd /root/autodl-tmp/task
```

Shared setup:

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

If `cuda_available = False`, stop and fix the GPU environment first.

## Full Commands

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

### N-MNIST RadLIF (`nmnistv2` Data-Aligned)

This variant only aligns the data protocol to the upstream `nmnistv2` cache family by disabling `first_saccade_only`:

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

### N-MNIST RLIF (`nmnistv2` Data-Aligned)

This variant only aligns the data protocol to the upstream `nmnistv2` cache family by disabling `first_saccade_only`:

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

### DVS Gesture RLIF (Official `gesture` MLP Path)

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

### Gesture EGRU (Current Sweep Crosses Near `g~=2.58`)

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

## Output Files

Each run writes:

- `*_metrics.json`
- `*_official_search_summary.json` when `official-search` is enabled
- `*_aggregate.json` for multi-seed runs

Use the aggregate JSON as the main summary.
