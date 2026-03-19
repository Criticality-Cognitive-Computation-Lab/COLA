# Shared COLA Package

`cola/` contains the reusable PyTorch-side COLA machinery.

## Files
- `update_rule.py`: shared COLA state buffers, alpha estimation, loop-gain estimation, and closed-form delta computation.
- `models/rnn.py`: RNN-shaped COLA rule builder.
- `models/cnn.py`: ConvRNN-shaped COLA rule builder.
- `models/snn.py`: spike / event-model COLA rule builder.
- `utils.py`: shared tensor reduction and denominator-stabilization helpers.

## Scope
This package only hosts the reusable update-rule logic. Task-specific model structure, datasets, scans, and evaluation code stay in `Compare_RNN/`, `Compare_CNN/`, and `Compare_SNN/`.
