"""RNN language-model task entrypoint for sequence utils."""

from __future__ import annotations

import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from common.sequence_core import (  # noqa: E402
    build_char_vocab,
    encode_text,
    run_lm_task,
    try_load_ptb_text,
)

__all__ = [
    "build_char_vocab",
    "encode_text",
    "run_lm_task",
    "try_load_ptb_text",
]
