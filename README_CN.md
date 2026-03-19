# COLA 仓库说明

当前工作区保留了 COLA 项目的完整任务覆盖。

## 目录结构
- `cola/`：共享的 PyTorch 版 COLA 更新规则。
- `Compare_RNN/`：RNN 侧任务、方法实现和分析脚本。
- `Compare_CNN/`：CNN / ConvRNN 侧任务实现。
- `Compare_SNN/`：SNN 侧任务实现。
- `data/`：数据集、原始资源和数据侧附件。
- `refs/`：论文和上游官方仓库。
- `main.tex`：当前论文主稿源文件。

## 约定
- 共享的 COLA 统计和闭式更新逻辑统一放在 `cola/update_rule.py`。
- 任务入口脚本继续保留在各自的 `Compare_* / task/` 目录下。

## 注意
- 部分readme没有指令的任务是当前尝试。