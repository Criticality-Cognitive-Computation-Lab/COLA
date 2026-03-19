# TASK_SPEC: pixelmnist_v1
"""RNN classification task entrypoint for pixelmnist."""

from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from pixel_mnist import main


if __name__ == "__main__":
    main()
