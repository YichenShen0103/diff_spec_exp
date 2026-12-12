import numpy as np

from dlmsd.spec.gaps import Gap
from dlmsd.spec.tables import NeighborTables, PrevMarginals
from dlmsd.spec.tree import build_tree, oracle_reach, prepare_trees


def _tables():
    tables = NeighborTables(vocab_size=32, table_k=8, mask_id=31)
    tables.S[10] = [11, 12, -1, -1, -1, -1, -1, -1]
    tables.S[11] = [13, -1, -1, -1, -1, -1, -1, -1]
    tables.S[12] = [14, -1, -1, -1, -1, -1, -1, -1]
    tables.Pd[20] = [19, -1, -1, -1, -1, -1, -1, -1]
    return tables


def test_build_tree_obeys_template_budget_and_target_in_gap():
    x = np.asarray([10, 31, 31, 31, 31, 31, 20])
    gap = Gap(1, 5, 0, 6)
    config = {
        "template": [[-1, 0], [-1, 1], [0, 0], [1, 0]],
        "cand_source": "table",
    }

    tree, remaining = build_tree(
        0, gap, 1, x, 6, _tables(), PrevMarginals(), config
    )

    assert [node.tok for node in tree.nodes] == [11, 12, 13]
    assert [node.target for node in tree.nodes] == [2, 2, 3]
    assert all(gap.l <= node.target <= gap.r for node in tree.nodes)
    assert remaining == 0


def test_prepare_trees_order_and_oracle_reach_follow_final_tokens():
    x = np.asarray([10, 31, 31, 31, 31, 31, 20])
    gap = Gap(1, 5, 0, 6)
    config = {
        "template": [[-1, 0], [0, 0]],
        "cand_source": "table",
        "max_extra_tokens": 8,
        "max_trees": 8,
        "use_left_tree": True,
    }

    plan = prepare_trees(x, [gap], _tables(), PrevMarginals(), config)

    assert [tree.dir for tree in plan.trees] == [1, -1]
    np.testing.assert_array_equal(oracle_reach(plan.trees[0], [10, 11, 13, 14, 15, 16, 20]), [1, 2, 3])
