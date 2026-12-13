from pathlib import Path

from dlmsd.utils.config import load_config


def test_named_tree_override_loads_the_selected_template():
    root = Path(__file__).resolve().parents[1]

    config = load_config(
        "configs/methods/ours.yaml",
        ["drafter.template=chain4", "decode.cache=none"],
        root,
    )

    assert config["drafter"]["template"] == [
        [-1, 0],
        [0, 0],
        [1, 0],
        [2, 0],
    ]
    assert config["decode"]["cache"] == "none"
