# Compare_RNN/task/lm: language-model task commands

Run every command from the repository root:
`python Compare_RNN/task/lm/<script>.py ...`

## Paper-alignment scope (`main.tex`)

Only the following two language-model tasks need to stay aligned with the current `main.tex` benchmark table:

| Task | COLA metric in `main.tex` | Standard run command |
| --- | --- | --- |
| PTB-Char LM | `1.8416` Loss | `python Compare_RNN/task/lm/ptb_char.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --ptb-block-size 80 --ptb-steps-per-epoch 300 --ptb-val-steps 60 --plot-path plots/rnn_ptb_char` |
| WikiText-2 Char LM | `2.8741` Loss | `python Compare_RNN/task/lm/wikitext2_char.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --ptb-block-size 80 --ptb-steps-per-epoch 200 --ptb-val-steps 60 --plot-path plots/rnn_wikitext2_char` |

`ptb_word.py` stays documented below, but it is not part of the current `main.tex` language-model benchmark alignment scope.

## Common arguments

- `--epochs/--scan-epochs/--seed`: training epochs / scan epochs / random seed
- `--ptb-block-size`: BPTT block length
- `--ptb-steps-per-epoch`: training steps per epoch
- `--ptb-val-steps`: validation steps per evaluation
- `--step-labels {final,fptt}`: whether to use FPTT surrogate soft labels
- `--no-eprop`: skip E-Prop
- `--no-plot`: disable plotting and result dumps
- `--plot-path`: output directory

## PTB Char LM: `ptb_char.py`

`--ptb-path` can point to a local PTB text directory. If omitted, `sequence_utils.try_load_ptb_text()` will try to download or load it according to the code path.

- Quick smoke test (limited characters + few steps)
  - `python Compare_RNN/task/lm/ptb_char.py --epochs 1 --scan-epochs 1 --ptb-max-chars 20000 --ptb-steps-per-epoch 20 --ptb-val-steps 10 --eval-every 1 --no-plot`
- Standard run
  - `python Compare_RNN/task/lm/ptb_char.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --ptb-block-size 80 --ptb-steps-per-epoch 300 --ptb-val-steps 60 --plot-path plots/rnn_ptb_char`

## PTB Word LM: `ptb_word.py`

This script supports `--dummy` to generate reproducible pseudo-text for debugging without a real PTB dataset.

- Quick smoke test (dummy data, no PTB required)
  - `python Compare_RNN/task/lm/ptb_word.py --dummy --epochs 1 --scan-epochs 1 --dummy-tokens 20000 --dummy-vocab 200 --ptb-steps-per-epoch 20 --ptb-val-steps 10 --eval-every 1 --no-plot`
- Standard run (real PTB)
  - `python Compare_RNN/task/lm/ptb_word.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --ptb-block-size 35 --ptb-steps-per-epoch 300 --ptb-val-steps 60 --plot-path plots/rnn_ptb_word`

## WikiText-2 Char LM: `wikitext2_char.py`

`--wikitext-path` should point to a directory containing `wiki.train.raw`, `wiki.valid.raw`, and `wiki.test.raw`. If not found, the script may fall back to HuggingFace `datasets` (requires `pip install datasets`).

- Quick smoke test (limited characters + few steps)
  - `python Compare_RNN/task/lm/wikitext2_char.py --epochs 1 --scan-epochs 1 --ptb-max-chars 20000 --ptb-steps-per-epoch 20 --ptb-val-steps 10 --eval-every 1 --no-plot`
- Standard run
  - `python Compare_RNN/task/lm/wikitext2_char.py --epochs 50 --scan-epochs 5 --batch-size 64 --hidden 128 --seed 42 --ptb-block-size 80 --ptb-steps-per-epoch 200 --ptb-val-steps 60 --plot-path plots/rnn_wikitext2_char`
