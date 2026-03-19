# Stage 6: Task-level IID Diagnostics (Row-MNIST)

This diagnostic trains a **BPTT RNN** on Row-Sequential MNIST or UCI HAR (IID init)
and computes H1/H2 metrics on the **true BPTT teaching signal** (pre-activation
gradient) measured on held-out batches, including a loop-gain closure residual.

Run:

```bash
python Compare_RNN\analysis\oll_stage6_task_iid\task_row_mnist_iid_diagnostics.py
```

Faster run (smaller data / fewer epochs):

```bash
python Compare_RNN\analysis\oll_stage6_task_iid\task_row_mnist_iid_diagnostics.py \
  --epochs 5 --train-limit 10000 --test-limit 1000 --probe-batches 20

UCI HAR example with automatic gain scan:

```bash
python Compare_RNN\analysis\oll_stage6_task_iid\task_row_mnist_iid_diagnostics.py \
  --task uci_har --auto-gain --scan-epochs 5 --epochs 20
```
```

Output:

- `paper_figure/stage6_task_iid_<timestamp>/results.json`
