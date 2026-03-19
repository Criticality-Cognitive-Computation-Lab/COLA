# SNN 任务目录

## 主要组成
- `classification/`：SHD、N-MNIST、DVS-Gesture、TIMIT 和 Event-GRU 相关实验。
- `common/snn_core.py`：共享 SNN 工具，以及 TIMIT / 通用脉冲任务主引擎。

## 结构说明
- `classification/shd.py` 包含 RLIF / RadLIF 主分类器核心，多个 SNN 任务会复用它。
- `classification/gesture_egru.py` 保留 Event-GRU 专用实现路径。
- `classification/sequence_utils.py` 为较简单的任务包装脚本重导出共享函数。
