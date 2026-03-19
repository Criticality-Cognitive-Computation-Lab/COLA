# RNN Tasks

## Main Engine
- `common/sequence_core.py`: shared data loading, training, evaluation, gain scan, plotting, and COLA local-rule logic.

## Task Groups
- `classification/`: row/pixel/permuted MNIST, CIFAR variants, SHD, UCI HAR.
- `regression/`: adding task, Lorenz variants, movie tasks, ready-set-go.
- `lm/`: PTB and WikiText-style language-modeling tasks.

## Standalone Historical Scripts
Top-level scripts such as `mnist.py`, `imdb.py`, `video.py`, and `wikitext2.py` are preserved for reference, but the grouped folders above are the cleaner entry points.
