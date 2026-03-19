# CNN 任务目录

## 主引擎
- `common/conv_core.py`：统一负责 ConvRNN 训练、评估、增益扫描、开销统计和绘图。

## 任务分组
- `classification/`：静态图像和事件流分类任务。
- `regression/`：在合适场景下复用 RNN `sequence_core` 的回归任务。
