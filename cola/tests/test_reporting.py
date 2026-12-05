import csv
import json

from compare.reporting import save_results_summary


def test_summary_preserves_json_payload_and_csv_format(tmp_path):
    methods = {
        "COLA": {
            "metric": 0.5,
            "history": [0.25, 0.5],
            "hparams": {"enabled": False, "note": "中文"},
        },
        "BPTT": {"metric": 0.0, "history": []},
    }
    config = {"options": {"z": 2, "a": "✓"}, "zero": 0, "missing": None}
    environment = {"git_dirty": False, "git_commit": None}

    save_results_summary(
        "Adding", "MSE", methods, tmp_path, "run",
        project_root=tmp_path, run_config=config, env_info=environment,
    )

    json_text = (tmp_path / "run_summary.json").read_text(encoding="utf-8")
    payload = json.loads(json_text)
    assert payload.pop("generated_at")
    assert payload == {
        "schema_version": 2,
        "task": "Adding",
        "metric_label": "MSE",
        "run_config": config,
        "environment": environment,
        "results": methods,
    }
    assert "中文" in json_text
    assert "✓" in json_text

    csv_path = tmp_path / "run_summary.csv"
    assert csv_path.read_bytes().endswith(b"\r\n")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames[:5] == ["task", "metric_label", "method", "metric", "val_metric"]
        assert reader.fieldnames[-8:] == [
            "history_len", "cfg_missing", "cfg_options", "cfg_zero",
            "env_git_commit", "env_git_dirty", "hp_enabled", "hp_note",
        ]

    first, second = rows
    assert first["method"] == "COLA"
    assert first["metric"] == "0.5"
    assert first["val_metric"] == ""
    assert first["history_len"] == "2"
    assert first["cfg_options"] == '{"a": "✓", "z": 2}'
    assert first["cfg_zero"] == "0"
    assert first["env_git_dirty"] == "False"
    assert first["hp_enabled"] == "False"
    assert first["hp_note"] == "中文"
    assert second["method"] == "BPTT"
    assert second["metric"] == "0.0"
    assert second["history_len"] == "0"
    assert second["hp_note"] == ""


def test_empty_options_collect_environment_and_write_empty_csv(tmp_path):
    save_results_summary(
        "Adding", "MSE", {}, tmp_path, "run",
        project_root=tmp_path, run_config={}, env_info={},
    )

    assert (tmp_path / "run_summary.csv").read_bytes() == b""
    payload = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert payload["run_config"] == {}
    assert payload["results"] == {}
    assert payload["environment"]["python_version"]
    assert payload["environment"]["torch_version"]
    assert isinstance(payload["environment"]["cuda_available"], bool)
    assert payload["environment"]["git_commit"] is None
    assert payload["environment"]["git_dirty"] is None


def test_missing_output_directory_skips_reporting(monkeypatch, tmp_path):
    def unexpected_environment_collection(*args, **kwargs):
        raise AssertionError("A disabled report should skip collecting environment information")

    monkeypatch.setattr("compare.reporting.collect_environment_info", unexpected_environment_collection)
    save_results_summary("Adding", "MSE", {}, None, "run", project_root=tmp_path)
