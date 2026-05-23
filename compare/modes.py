"""Operational-mode helpers shared by comparison entrypoints.

The paper's default initialization is the direct two-point Lyapunov estimate.
Grid scans remain useful diagnostics, but they should be selected explicitly as
``--run-mode sweep`` so a normal run does not silently spend a search budget.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

RUN_MODE_CHOICES = ("unit", "sweep")
GAIN_INIT_CHOICES = ("auto", "scan", "unit_lyap", "two_point_logfit", "lyap_scan")
DEFAULT_UNIT_GAIN_INIT = "two_point_logfit"
DEFAULT_SWEEP_GAIN_INIT = "scan"


def _parser_has_option(parser: argparse.ArgumentParser, option: str) -> bool:
    return any(option in action.option_strings for action in parser._actions)


def add_operational_mode_args(parser: argparse.ArgumentParser) -> None:
    """Add Unit/Sweep controls to an argparse parser if they are not present."""

    if not _parser_has_option(parser, "--run-mode"):
        parser.add_argument(
            "--run-mode",
            type=str,
            choices=list(RUN_MODE_CHOICES),
            default=os.environ.get("COLA_RUN_MODE", "unit"),
            help=(
                "unit runs one selected initialization; sweep performs a gain "
                "search/parameter scan. Defaults to COLA_RUN_MODE or unit."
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

    raw = str(value or "unit").strip().lower().replace("-", "_")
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


def resolve_run_mode(args: Any, *, default: str = "unit") -> str:
    """Resolve run mode from args, environment, then a safe default."""

    value = getattr(args, "run_mode", None)
    if value is None:
        value = os.environ.get("COLA_RUN_MODE", default)
    return normalize_run_mode(str(value))


def resolve_gain_init_mode(
    args: Any,
    *,
    default: str = "auto",
    unit_default: str = DEFAULT_UNIT_GAIN_INIT,
    sweep_default: str = DEFAULT_SWEEP_GAIN_INIT,
) -> str:
    """Resolve gain initialization consistently across legacy entrypoints.

    Older task scripts used ``default="scan"`` before run modes existed. In
    unit mode that legacy default is interpreted as ``two_point_logfit`` so the
    primary experiment path matches the methodology in ``main.tex``. Users who
    want the old grid search should set ``--run-mode sweep``.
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

