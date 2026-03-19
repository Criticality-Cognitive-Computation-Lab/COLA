# 共享 COLA 包

`cola/` 目录集中放置可复用的 PyTorch 版 COLA 公共逻辑。

## 文件说明
- `update_rule.py`：COLA 状态缓存、`alpha` 估计、loop gain 估计和闭式 `delta` 计算。
- `models/rnn.py`：面向 RNN 张量形状的规则构造器。
- `models/cnn.py`：面向 ConvRNN 张量形状的规则构造器。
- `models/snn.py`：面向脉冲 / 事件模型的规则构造器。
- `utils.py`：共享的张量归约和分母稳定化工具。

## 边界
这里只放公共更新规则。任务特有的模型结构、数据加载、扫描和评估逻辑仍保留在 `Compare_RNN/`、`Compare_CNN/`、`Compare_SNN/` 中。
