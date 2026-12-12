from __future__ import annotations

import numpy as np
import pytest
import torch

from dlmsd.adapter import KVCache
from dlmsd.decoding.engine import DecodeState
from dlmsd.spec.gaps import Gap, find_gaps
from dlmsd.spec.layout import build_layout, check_invariants
from dlmsd.spec.tables import NeighborTables, PrevMarginals
from dlmsd.spec.tree import DraftPlan, make_chain_tree, prepare_trees


MASK = 31


def _state(values: list[int], bs: int, be: int, step: int = 0, kv=None):
    x = np.asarray(values, dtype=np.int64)
    return DecodeState(
        x=x,
        x_gpu=torch.as_tensor(x, dtype=torch.long).unsqueeze(0),
        prompt_len=bs,
        N=len(x),
        bs=bs,
        be=be,
        step_in_block=step,
        kv=kv,
    )


def _sample():
    x = [0, MASK, MASK, 3, MASK, MASK]
    tables = NeighborTables(32, 8, MASK)
    tables.Pd[3, :2] = [4, 5]
    tables.S[3, :2] = [6, 7]
    config = {
        "template": [
            [-1, 0],
            [-1, 1],
            [-1, 2],
            [0, 0],
            [0, 1],
            [1, 0],
            [3, 0],
            [3, 1],
            [4, 0],
            [5, 0],
            [2, 0],
            [6, 0],
            [6, 1],
            [7, 0],
            [11, 0],
            [14, 0],
        ],
        "mask_id": MASK,
        "cand_source": "table",
        "max_extra_tokens": 96,
        "max_trees": 8,
        "use_left_tree": True,
    }
    plan = prepare_trees(
        np.asarray(x),
        find_gaps(np.asarray(x), 0, len(x), MASK),
        tables,
        PrevMarginals(),
        config,
    )
    return _state(x, 0, len(x)), plan, config


def test_layout_matches_hard_coded_two_gap_example():
    state, plan, config = _sample()
    layout = build_layout(state, plan, config)

    expected_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )

    assert [tree.dir for tree in plan.trees] == [-1, 1]
    assert layout.input_ids[0, 6:].tolist() == [4, MASK, 5, MASK, 6, MASK, 7, MASK]
    assert layout.position_ids[0].tolist() == [0, 1, 2, 3, 4, 5, 2, 1, 2, 1, 4, 5, 4, 5]
    assert torch.equal(layout.attn_mask[0, 0].cpu(), expected_mask)
    assert layout.logits_rows.tolist() == [1, 2, 4, 5, 7, 9, 11, 13]
    check_invariants(layout)


@pytest.mark.parametrize(
    "template",
    [
        [[-1, 0], [0, 0], [1, 0], [2, 0]],
        [[-1, 0], [-1, 1], [0, 0], [0, 1], [1, 0], [2, 0], [3, 0], [5, 0]],
        [
            [-1, 0],
            [-1, 1],
            [-1, 2],
            [0, 0],
            [0, 1],
            [1, 0],
            [3, 0],
            [3, 1],
            [4, 0],
            [5, 0],
            [2, 0],
            [6, 0],
            [6, 1],
            [7, 0],
            [11, 0],
            [14, 0],
        ],
    ],
)
def test_random_templates_and_budgets_satisfy_ours_invariants(template):
    rng = np.random.default_rng(42)
    for _ in range(12):
        x = rng.integers(1, 30, size=20, dtype=np.int64)
        masked = rng.random(20) < 0.35
        masked[:2] = False
        gap_start = int(rng.integers(2, 10))
        gap_end = min(gap_start + int(rng.integers(2, 8)), len(x) - 1)
        masked[gap_start:gap_end] = True
        masked[-1] = False
        x[masked] = MASK
        tables = NeighborTables(32, 8, MASK)
        for row in range(32):
            choices = rng.choice(np.r_[1:MASK], size=8, replace=False)
            tables.S[row] = choices
            tables.Pd[row] = choices[::-1]
        config = {
            "template": template,
            "mask_id": MASK,
            "cand_source": "table",
            "max_extra_tokens": int(rng.integers(2, 34)),
            "max_trees": 5,
            "use_left_tree": True,
        }
        gaps = find_gaps(x, 1, len(x), MASK)
        plan = prepare_trees(x, gaps, tables, PrevMarginals(), config)
        layout = build_layout(_state(x.tolist(), 1, len(x)), plan, config)
        check_invariants(layout)


@pytest.mark.parametrize("cache_mode", ["prefix", "dual"])
def test_cached_layout_keeps_all_past_columns_visible(cache_mode):
    x = [2, 3, MASK, MASK, MASK, MASK, 4, 5]
    gap = Gap(2, 5, 1, 6)
    tree = make_chain_tree(gap, 1, 1, 3, [8, 9])
    positions = [0, 1] if cache_mode == "prefix" else [0, 1, 6, 7]
    cache_length = len(positions)
    layers = [(torch.zeros(1, 1, cache_length, 2), torch.zeros(1, 1, cache_length, 2))]
    cache = KVCache(layers, torch.tensor(positions, dtype=torch.long))
    plan = DraftPlan([gap], [tree])
    config = {"decode": {"cache": cache_mode}, "model": {"mask_id": MASK}}
    state = _state(x, 2, 6, step=1, kv=cache)

    layout = build_layout(state, plan, config)

    assert layout.fed_positions == (list(range(2, 8)) if cache_mode == "prefix" else [2, 3, 4, 5])
    assert bool(layout.attn_mask[..., :cache_length].all())
    check_invariants(layout)


def test_simsd_chain_layout_transitive_leak_is_detected():
    state = _state([2, MASK, MASK, MASK, MASK], 0, 5)
    gap = Gap(1, 4, 0, None)
    tree = make_chain_tree(gap, 1, 0, 2, [7, 8])
    plan = DraftPlan([gap], [tree])
    layout = build_layout(state, plan, {"mask_id": MASK}, layout="simsd_chain")

    assert layout.attn_mask is not None
    with pytest.raises(AssertionError, match="I3"):
        check_invariants(layout)
