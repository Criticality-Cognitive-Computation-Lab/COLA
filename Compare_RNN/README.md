# Compare_RNN

RNN-side experiments live here.

## Layout
- `task/`: main task entry scripts.
- `methods/`: RNN-specific baseline implementations such as strict FPTT and E-Prop.
- `analysis/`: probe scripts and diagnostics used to study COLA assumptions.

The main shared training engine is `task/common/sequence_core.py`, and its reusable COLA statistics now delegate to `cola/`.
