from pathlib import Path

import pytest
import yaml

from scripts.run_m4_sweep import _check_output_directory, _has_matching_result


def test_sweep_reuses_only_a_run_with_matching_full_config(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = {"model": {"device": "cuda:1"}, "decode": {"cache": "dual"}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "summary.json").write_text("{}\n", encoding="utf-8")

    assert _has_matching_result(run_dir, config)
    assert not _has_matching_result(
        run_dir,
        {"model": {"device": "cuda:2"}, "decode": {"cache": "dual"}},
    )
    with pytest.raises(ValueError, match="--tag-prefix"):
        _check_output_directory(run_dir)
