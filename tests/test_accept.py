from __future__ import annotations

import numpy as np

from dlmsd.spec.accept import accept, walk
from dlmsd.spec.gaps import Gap
from dlmsd.spec.tables import TopK
from dlmsd.spec.tree import DraftPlan, make_chain_tree


def _distribution(token: int, confidence: float) -> TopK:
    return TopK(np.asarray([token], dtype=np.int64), np.asarray([confidence], dtype=np.float32))


def _tree(direction: int = 1, tokens: list[int] | None = None, tid: int = 0):
    tokens = [7, 8] if tokens is None else tokens
    gap = Gap(1, 5, 0, 6)
    tree = make_chain_tree(gap, direction, 0 if direction == 1 else 6, 10, tokens)
    tree.tid = tid
    return gap, tree


def _predictions(base: dict[int, TopK], q: dict[tuple[int, int], TopK] | None = None):
    return type("Predictions", (), {"base": base, "q": q or {}})()


def test_walk_follows_base_commit_then_accepts_tree_query():
    _, tree = _tree()
    predictions = _predictions(
        {1: _distribution(7, 0.55)},
        {
            (0, 0): _distribution(8, 0.96),
            (0, 1): _distribution(9, 0.1),
        },
    )
    commits = {1: (7, "base")}

    added = walk(tree, predictions, commits, {"tau_spec": 0.9, "depth1_rule": "tau_spec"})

    assert added == [2]
    assert commits == {1: (7, "base"), 2: (8, 0)}


def test_walk_stops_below_threshold_and_accepts_bonus_token():
    _, tree = _tree()
    low_confidence = _predictions({1: _distribution(7, 0.89)})
    assert walk(tree, low_confidence, {}, {"tau_spec": 0.9}) == []

    bonus = _predictions({1: _distribution(9, 0.95)})
    commits = {}
    assert walk(tree, bonus, commits, {"tau_spec": 0.9}) == [1]
    assert commits == {1: (9, 0)}


def test_walk_honors_base_only_depth_one_rule():
    _, tree = _tree()
    predictions = _predictions({1: _distribution(7, 1.0)})

    assert walk(
        tree,
        predictions,
        {},
        {"tau_spec": 0.9, "depth1_rule": "base_only"},
    ) == []


def test_walk_stops_when_another_tree_owns_the_target_commit():
    _, tree = _tree()
    predictions = _predictions({1: _distribution(7, 0.99)})
    commits = {1: (9, 1)}

    assert walk(tree, predictions, commits, {"tau_spec": 0.9}) == []
    assert commits == {1: (9, 1)}


def test_no_touch_blocks_neighbor_tree_commit_and_best_side_ties_right():
    gap = Gap(1, 5, 0, 6)
    right = make_chain_tree(gap, 1, 0, 10, [7, 8, 12])
    left = make_chain_tree(gap, -1, 6, 11, [9])
    left.tid = 1
    predictions = _predictions(
        {
            1: _distribution(7, 0.99),
            5: _distribution(9, 0.99),
        },
        {
            (0, 0): _distribution(8, 0.99),
            (0, 1): _distribution(12, 0.99),
            (0, 2): _distribution(13, 0.99),
        },
    )
    plan = DraftPlan([gap], [right, left])
    commits = {}

    added = accept(plan, predictions, commits, {"tau_spec": 0.9, "gap_policy": "no_touch"})
    assert added == [1, 2, 3, 4]
    assert 5 not in commits

    right_tie = make_chain_tree(gap, 1, 0, 10, [7])
    left_tie = make_chain_tree(gap, -1, 6, 11, [9])
    left_tie.tid = 1
    tie_plan = DraftPlan([gap], [right_tie, left_tie])
    tie_preds = _predictions(
        {1: _distribution(7, 0.99), 5: _distribution(9, 0.99)},
        {
            (0, 0): _distribution(10, 0.99),
            (1, 0): _distribution(10, 0.99),
        },
    )
    tie_commits = {}

    assert accept(
        tie_plan,
        tie_preds,
        tie_commits,
        {"tau_spec": 0.9, "gap_policy": "best_side"},
    ) == [1, 2]
    assert tie_commits == {1: (7, 0), 2: (10, 0)}
