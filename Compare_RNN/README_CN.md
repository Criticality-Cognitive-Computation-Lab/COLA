# Compare_RNN

这里放置 RNN 侧实验代码。

## 结构
- `task/`：主要任务入口脚本。
- `methods/`：RNN 侧基线方法实现，如 strict FPTT 和 E-Prop。
- `analysis/`：用于检验 COLA 假设的探针和诊断脚本。

共享训练主引擎位于 `task/common/sequence_core.py`，其中可复用的 COLA 统计已经统一委托给 `cola/`。
