# SNN Tasks

## Main Components
- `classification/`: SHD, N-MNIST, DVS-Gesture, TIMIT, and Event-GRU experiments.
- `common/snn_core.py`: shared SNN utilities and the TIMIT / common spiking task engine.

## Structure Notes
- `classification/shd.py` contains the main RLIF / RadLIF classifier core reused by multiple SNN tasks.
- `classification/gesture_egru.py` keeps the Event-GRU-specific path.
- `classification/sequence_utils.py` re-exports shared helpers for the simpler task wrappers.
