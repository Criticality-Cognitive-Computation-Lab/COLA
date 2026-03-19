"""Factory exports for architecture-specific COLA builders."""

from .cnn import build_cnn_cola_rule
from .rnn import build_rnn_cola_rule
from .snn import build_snn_cola_rule

__all__ = [
    "build_cnn_cola_rule",
    "build_rnn_cola_rule",
    "build_snn_cola_rule",
]
