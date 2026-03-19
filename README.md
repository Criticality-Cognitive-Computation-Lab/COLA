# COLA Repository

This workspace keeps the full task coverage for the COLA project while separating implementation code, shared update rules, datasets, and external references.

## Layout
- `cola/`: shared PyTorch COLA update-rule package.
- `Compare_RNN/`: RNN task implementations, analysis scripts, and RNN-specific baselines.
- `Compare_CNN/`: ConvRNN / iterative vision task implementations.
- `Compare_SNN/`: spiking task implementations.
- `data/`: datasets, raw assets, and dataset-side reference files only.
- `refs/`: papers and upstream official repositories only.
- `main.tex`: current manuscript source.

## Repository Rules
- Shared COLA statistics live in `cola/update_rule.py` and are reused by the main RNN/CNN/SNN implementations.
- Task entry scripts stay inside each `Compare_* / task/` tree so existing CLI paths remain stable.

## Attention
- There are some other tasks in folders, but they are all attempts.