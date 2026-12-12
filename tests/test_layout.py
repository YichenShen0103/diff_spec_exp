from __future__ import annotations

import numpy as np
import pytest
import torch

from dlmsd.adapter import KVCache, model_forward
from dlmsd.decoding.engine import DecodeState
from dlmsd.models.llada.configuration_llada import ActivationType, ModelConfig
from dlmsd.models.llada.modeling_llada import LLaDAModel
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


def _two_chain_case():
    x = [10, MASK, MASK, 11, MASK, MASK, 12]
    first_gap = Gap(1, 2, 0, 3)
    second_gap = Gap(4, 5, 3, 6)
    first_tree = make_chain_tree(first_gap, 1, 0, 10, [20])
    second_tree = make_chain_tree(second_gap, 1, 3, 11, [21])
    second_tree.tid = 1
    return (
        _state(x, 0, len(x)),
        DraftPlan([first_gap, second_gap], [first_tree, second_tree]),
        {"mask_id": MASK},
    )


def _small_model():
    config = ModelConfig(
        d_model=32,
        n_heads=4,
        n_kv_heads=4,
        n_layers=2,
        mlp_hidden_size=64,
        vocab_size=64,
        embedding_size=64,
        activation_type=ActivationType.silu,
        block_type="llama",
        rope=True,
        rope_theta=10000.0,
        max_sequence_length=32,
        attention_dropout=0.0,
        residual_dropout=0.0,
        init_device="cpu",
    )
    torch.manual_seed(29)
    return LLaDAModel(config).eval()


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


def test_simsd_two_chain_slots_are_global_and_isolated():
    state, plan, config = _two_chain_case()
    layout = build_layout(state, plan, config, layout="simsd_chain")

    assert layout.attn_mask is not None
    mask = layout.attn_mask[0, 0].cpu()
    assert [extra.tid for extra in layout.extras] == [0, 0, 0, 1, 1, 1]
    assert [extra.kind for extra in layout.extras] == [
        "simsd_d",
        "simsd_q",
        "simsd_q",
        "simsd_d",
        "simsd_q",
        "simsd_q",
    ]
    assert layout.simsd_rows == {(0, 1): 8, (0, 2): 9, (1, 1): 11, (1, 2): 12}
    assert layout.logits_rows.tolist() == [1, 2, 4, 5, 8, 9, 11, 12]
    expected_extra_visibility = torch.tensor(
        [
            [1, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 0, 0],
            [1, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 0, 1, 0, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[7:13, 7:13], expected_extra_visibility)
    assert not bool(mask[7:10, 10:13].any())
    assert not bool(mask[10:13, 7:10].any())
    with pytest.raises(AssertionError, match="I3"):
        check_invariants(layout)


@pytest.mark.parametrize("layout_kind", ["ours", "simsd_chain"])
def test_every_base_row_sees_all_base_keys_and_no_extra_keys(layout_kind):
    state, plan, config = _two_chain_case()
    layout = build_layout(state, plan, config, layout=layout_kind)

    assert layout.attn_mask is not None
    fed_count = len(layout.fed_positions)
    base_rows = layout.attn_mask[0, 0, :fed_count]
    assert torch.equal(
        base_rows[:, :fed_count],
        torch.ones((fed_count, fed_count), dtype=torch.bool, device=base_rows.device),
    )
    assert torch.equal(
        base_rows[:, fed_count:],
        torch.zeros(
            (fed_count, len(layout.extras)),
            dtype=torch.bool,
            device=base_rows.device,
        ),
    )


@pytest.mark.parametrize("layout_kind", ["ours", "simsd_chain"])
def test_base_logits_match_baseline_without_extra_rows(layout_kind):
    state, plan, config = _two_chain_case()
    layout = build_layout(state, plan, config, layout=layout_kind)
    model = _small_model()
    base_positions = list(range(state.N))
    position_ids = torch.arange(state.N).unsqueeze(0)
    with torch.inference_mode():
        baseline = model_forward(
            model,
            state.x_gpu,
            position_ids,
            None,
            None,
            use_cache=False,
            logits_rows=torch.as_tensor(base_positions),
        ).logits[0]
        with_extras = model_forward(
            model,
            layout.input_ids,
            layout.position_ids,
            layout.attn_mask,
            layout.past_kv,
            use_cache=False,
            logits_rows=torch.arange(len(layout.fed_positions)),
        ).logits[0]

    for baseline_index, position in enumerate(base_positions):
        layout_row = layout.base_rows[position]
        torch.testing.assert_close(
            with_extras[layout_row],
            baseline[baseline_index],
            atol=1e-4,
            rtol=1e-4,
        )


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
