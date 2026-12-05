import pytest

from tools.run_multiseed_summary import ensure_no_conflicting_args


@pytest.mark.parametrize(
    "flags",
    [
        ["--seed", "42"],
        ["--seed=42"],
        ["--plot-path=runs/custom"],
        ["--plot-dir", "runs"],
        ["--plot_tag=custom"],
        ["--no-plot"],
    ],
)
def test_multiseed_rejects_flags_managed_by_launcher(flags):
    option = flags[0].partition("=")[0]
    with pytest.raises(ValueError, match=option):
        ensure_no_conflicting_args(flags)


def test_multiseed_accepts_experiment_flags():
    ensure_no_conflicting_args(["--run-mode", "sweep", "--gain-init=scan"])
