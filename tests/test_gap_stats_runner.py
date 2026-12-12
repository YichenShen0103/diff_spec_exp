from pathlib import Path

from dlmsd.spec.tree import prepare_trees
from dlmsd.spec.gaps import Gap
from dlmsd.spec.tables import NeighborTables, PrevMarginals

from scripts.run_gap_stats import _m2_config


def test_m2_config_keeps_t16_node_template_and_required_baseline_settings():
    root = Path(__file__).resolve().parents[1]
    config = _m2_config(
        {
            "decode": {"cache": "dual", "base_rule": "vanilla_top1", "tau_base": 0.2},
            "eval": {"dataset": "humaneval", "split": "test", "limit": 1},
        },
        root,
    )

    assert config["decode"] == {
        "cache": "none",
        "base_rule": "threshold",
        "tau_base": 0.9,
    }
    assert config["eval"]["dataset"] == "gsm8k"
    assert config["eval"]["split"] == "dev"
    assert config["eval"]["limit"] == 200
    assert config["drafter"]["template_name"] == "t16"
    assert isinstance(config["drafter"]["template"], list)
    assert len(config["drafter"]["template"]) == 16

    plan = prepare_trees(
        [10, 126336, 126336, 20],
        [Gap(1, 2, 0, None)],
        NeighborTables(32, 8, 126336),
        PrevMarginals(),
        config["drafter"],
    )
    assert plan.trees == []
