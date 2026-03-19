# Stage 5: Memory Capacity (MC) Gain Sweep

This sweep measures linear memory capacity vs. gain and overlays the
maximum Lyapunov exponent, to verify that memory peaks near the
edge-of-chaos regime.

Run:

```bash
python Compare_RNN\analysis\oll_stage5_memory_capacity\memory_capacity_sweep.py
```

Smaller / faster run:

```bash
python Compare_RNN\analysis\oll_stage5_memory_capacity\memory_capacity_sweep.py \
  --seed-start 120 --seed-end 124 --gain-points 9 --time-steps 2000 \
  --train-len 900 --test-len 500 --max-delay 60
```

Output:

- `paper_figure/stage5_memory_capacity_<timestamp>/results.json`
- `paper_figure/stage5_memory_capacity_<timestamp>/mc_gain_sweep.pdf/.png`
