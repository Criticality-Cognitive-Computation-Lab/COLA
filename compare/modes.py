"""Resolve run modes and gain initialization for comparison entrypoints."""

from __future__ import annotations

import argparse
import os
from typing import Any

import numpy as np

RUN_MODE_CHOICES = ("unit", "sweep")
GAIN_INIT_CHOICES = ("auto", "scan", "unit_lyap", "two_point_logfit", "lyap_scan")
DEFAULT_RUN_MODE = "sweep"
DEFAULT_UNIT_GAIN_INIT = "two_point_logfit"
DEFAULT_SWEEP_GAIN_INIT = "scan"


def parse_gain_grid(gains_spec: str | None, default_grid: np.ndarray) -> np.ndarray:
    """Parse explicit gains as float32 and preserve the task's fallback grid."""
    if gains_spec:
        gains = np.array([float(value) for value in str(gains_spec).split(",") if value.strip()], dtype=np.float32)
        if gains.size:
            return gains
    return default_grid


def _parser_has_option(parser: argparse.ArgumentParser, option: str) -> bool:
    return any(option in action.option_strings for action in parser._actions)


def add_operational_mode_args(parser: argparse.ArgumentParser) -> None:
    """Add Unit/Sweep controls to an argparse parser if they are not present."""

    if not _parser_has_option(parser, "--run-mode"):
        parser.add_argument(
            "--run-mode",
            type=str,
            choices=list(RUN_MODE_CHOICES),
            default=os.environ.get("COLA_RUN_MODE") or DEFAULT_RUN_MODE,
            help=(
                "unit runs one selected initialization. sweep searches a gain grid. "
                f"Defaults to COLA_RUN_MODE or {DEFAULT_RUN_MODE}."
            ),
        )
    if not _parser_has_option(parser, "--gain-init"):
        parser.add_argument(
            "--gain-init",
            type=str,
            choices=list(GAIN_INIT_CHOICES),
            default="auto",
            help=(
                "Initialization selector. auto maps to two_point_logfit in "
                "unit mode and scan in sweep mode."
            ),
        )


def normalize_run_mode(value: str | None) -> str:
    """Normalize aliases while keeping the public API limited to unit/sweep."""

    raw = str(value or DEFAULT_RUN_MODE).strip().lower().replace("-", "_")
    aliases = {
        "single": "unit",
        "one": "unit",
        "single_run": "unit",
        "grid": "sweep",
        "search": "sweep",
        "scan": "sweep",
        "parameter_search": "sweep",
    }
    mode = aliases.get(raw, raw)
    if mode not in RUN_MODE_CHOICES:
        raise ValueError(f"Unsupported run_mode={value!r}; expected one of {RUN_MODE_CHOICES}.")
    return mode


def resolve_run_mode(args: Any, *, default: str = DEFAULT_RUN_MODE) -> str:
    """Resolve run mode from args, environment, then the default."""

    value = getattr(args, "run_mode", None)
    if value is None:
        value = os.environ.get("COLA_RUN_MODE") or default
    return normalize_run_mode(str(value))


def resolve_gain_init_mode(
    args: Any,
    *,
    default: str = "auto",
    unit_default: str = DEFAULT_UNIT_GAIN_INIT,
    sweep_default: str = DEFAULT_SWEEP_GAIN_INIT,
) -> str:
    """Resolve the requested gain initialization for the selected run mode.

    In unit mode, ``scan`` is interpreted as ``auto`` for entrypoints that
    historically used ``scan`` as their parser default.
    """

    mode = str(getattr(args, "gain_init", os.environ.get("COLA_GAIN_INIT", default)) or default)
    mode = mode.strip().lower().replace("-", "_")
    if mode not in GAIN_INIT_CHOICES:
        raise ValueError(f"Unsupported gain_init={mode!r}; expected one of {GAIN_INIT_CHOICES}.")

    run_mode = resolve_run_mode(args)
    if mode == "auto":
        return sweep_default if run_mode == "sweep" else unit_default
    if run_mode == "unit" and mode == "scan":
        return unit_default
    return mode

