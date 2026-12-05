import argparse

import pytest

from compare.modes import add_operational_mode_args, resolve_gain_init_mode, resolve_run_mode


@pytest.mark.parametrize(
    ("environment", "flags", "expected_mode", "expected_gain_init"),
    [
        (None, [], "sweep", "scan"),
        ("", [], "sweep", "scan"),
        ("unit", [], "unit", "two_point_logfit"),
        ("single", [], "unit", "two_point_logfit"),
        ("unit", ["--run-mode", "sweep"], "sweep", "scan"),
        ("sweep", ["--run-mode", "unit"], "unit", "two_point_logfit"),
        (None, ["--gain-init", "unit_lyap"], "sweep", "unit_lyap"),
        (None, ["--run-mode", "unit", "--gain-init", "scan"], "unit", "two_point_logfit"),
    ],
)
def test_cli_run_mode(monkeypatch, environment, flags, expected_mode, expected_gain_init):
    if environment is None:
        monkeypatch.delenv("COLA_RUN_MODE", raising=False)
    else:
        monkeypatch.setenv("COLA_RUN_MODE", environment)

    parser = argparse.ArgumentParser()
    add_operational_mode_args(parser)
    args = parser.parse_args(flags)

    assert resolve_run_mode(args) == expected_mode
    assert resolve_gain_init_mode(args) == expected_gain_init


def test_programmatic_run_mode_default(monkeypatch):
    monkeypatch.delenv("COLA_RUN_MODE", raising=False)
    monkeypatch.delenv("COLA_GAIN_INIT", raising=False)
    args = argparse.Namespace()

    assert resolve_run_mode(args) == "sweep"
    assert resolve_gain_init_mode(args) == "scan"
    assert resolve_run_mode(args, default="unit") == "unit"

    monkeypatch.setenv("COLA_RUN_MODE", "")
    assert resolve_run_mode(args, default="unit") == "unit"
