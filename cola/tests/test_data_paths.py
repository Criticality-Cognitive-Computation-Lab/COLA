from compare.paths import DATA_ROOT_ENV_KEYS, resolve_data_root


def test_data_root_keeps_aliases_across_search_locations(monkeypatch, tmp_path):
    for key in DATA_ROOT_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    first = tmp_path / "first-cache"
    second = tmp_path / "second-cache"
    first.mkdir()
    second.mkdir()
    (second / "test-unique-dataset.zip").touch()
    monkeypatch.setenv("COLA_DATA_ROOT", str(first))
    monkeypatch.setenv("AUTODL_DATA_ROOT", str(second))

    assert resolve_data_root(
        "unique_dataset", iter(["test_unique_dataset"]), project_root=tmp_path
    ) == second
