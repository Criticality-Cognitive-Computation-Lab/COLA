import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

from compare.shims import import_from_task_common


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_task_shims_share_canonical_modules_without_replacing_common(monkeypatch):
    unrelated_common = ModuleType("common")
    monkeypatch.setitem(sys.modules, "common", unrelated_common)
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))

    for family, module in (("Compare_RNN", "sequence_core"), ("Compare_CNN", "conv_core")):
        shim_exports = import_from_task_common(
            file=__file__, family=family, module=module, names=("run_classification_task",)
        )
        canonical = import_module(f"{family}.task.common.{module}")
        assert sys.modules.get("common") is unrelated_common
        assert shim_exports["run_classification_task"] is canonical.run_classification_task


@pytest.mark.parametrize(
    ("module", "dependencies"),
    [
        ("Compare_CNN.task.classification.fashion_mnist", ()),
        ("Compare_SNN.task.classification.shd", ("h5py", "tonic")),
    ],
)
def test_task_help_works_as_script_and_module(module, dependencies):
    for dependency in dependencies:
        pytest.importorskip(dependency)

    script = str(Path(*module.split(".")).with_suffix(".py"))
    for launch in ([script], ["-m", module]):
        result = subprocess.run(
            [sys.executable, "-B", *launch, "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert "--run-mode" in result.stdout
