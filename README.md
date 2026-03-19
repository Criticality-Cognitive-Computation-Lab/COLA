# COLA Repository

This repository contains the implementation, experiment runbooks, and comparison assets for the COLA project across RNN, CNN, and SNN settings. The codebase is organized so that shared update rules remain centralized while runnable tasks, analysis scripts, and baseline-specific instructions stay close to the corresponding experiment folders.

## Repository Structure
- `cola/`: shared PyTorch COLA package, including the update rule, model adapters, and utility functions reused across experiments.
- `Compare_RNN/`: RNN baselines, task entrypoints, method implementations, and diagnostic analysis scripts.
- `Compare_CNN/`: CNN / ConvRNN task implementations and supporting utilities.
- `Compare_SNN/`: spiking neural network task implementations, AutoDL runbooks, and benchmark-alignment scripts.
- `refs/`: reference papers, upstream official repositories, and frozen comparison assets used for verification and reproduction context.
- `tools/`: helper scripts for experiment orchestration, monitoring, and paper-scale run management.

## Documentation Conventions
- The root `README.md` provides the repository-level overview and organization rules.
- Each maintained top-level module directory includes its own `README.md` / `README_CN.md`.
- Runnable task folders under `Compare_* / task/` also keep colocated README files with environment setup, commands, presets, and expected outputs when that task is actively maintained.
- When reproducing a result, start from the README nearest to that task rather than assuming a single global command surface.

## Repository Rules
- Shared COLA statistics and closed-form update logic live in `cola/update_rule.py` and are reused by the main RNN/CNN/SNN implementations.
- Task entry scripts remain inside each `Compare_* / task/` tree so existing CLI paths stay stable.
- Manuscript TeX sources such as `main.tex` and `report.tex` are intentionally kept out of the GitHub code snapshot.

## Notes
- Some auxiliary task folders record exploratory or intermediate attempts rather than finalized benchmark pipelines; for reproducible runs, treat the folders with explicit runbook commands as the authoritative entry points.

