# Compare_CNN

CNN / ConvRNN-side experiments live here.

## Layout
- `task/`: task entry scripts.
- `task/common/conv_core.py`: shared ConvRNN engine, including the CNN-shaped COLA local rule.

The shared COLA state tracking in the local rule now comes from `cola/`.
