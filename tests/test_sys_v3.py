from __future__ import annotations
import os
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch

from dlmsd.utils.config import load_config, perf_options, PERF_FLAGS
from dlmsd.eval.runner import sdp_context, table_digest, _make_drafter
from dlmsd.adapter import KVCache, model_forward
from dlmsd.decoding.engine import DecodeState, generate
from dlmsd.spec import layout
from dlmsd.spec.gaps import Gap
from dlmsd.spec.tree import DraftPlan, make_chain_tree
from dlmsd.spec.tables import NeighborTables, PrevMarginals
from dlmsd.models.llada import modeling_llada as llada
from dlmsd.models.llada.configuration_llada import ActivationType, ModelConfig

ROOT = Path(__file__).resolve().parents[1]
SYS = "configs/methods/ours_mix_v2_sys.yaml"


def test_config():
    for flag in PERF_FLAGS:
        assert not perf_options({})[flag]
        assert not load_config("configs/methods/ours_mix_v2.yaml", [], ROOT)["perf"][
            flag
        ]
        c = load_config(SYS, [f"perf.{flag}=false"], ROOT)
        assert all(c["perf"][f] == (f != flag) for f in PERF_FLAGS)
    for value in [
        "fast_layout=0",
        "reuse_rope=1",
        'efficient_sdp="true"',
        "fast_ema=null",
        "typo=true",
    ]:
        with pytest.raises(ValueError, match="perf"):
            load_config(SYS, ["perf." + value], ROOT)
    old = torch.backends.cuda.mem_efficient_sdp_enabled()
    for setting in [None, not old, old]:
        with sdp_context({"perf": {"efficient_sdp": setting}}) as info:
            assert info["loaded"] == old and info["effective"] == (
                setting if setting is not None else old
            )
        assert torch.backends.cuda.mem_efficient_sdp_enabled() == old
    with pytest.raises(RuntimeError):
        with sdp_context({"perf": {"efficient_sdp": not old}}):
            raise RuntimeError()
    assert torch.backends.cuda.mem_efficient_sdp_enabled() == old


def state_for(x, bs, be, mode, step):
    past = list(range(bs)) + (list(range(be, len(x))) if mode == "dual" else [])
    k = torch.zeros(1, 1, len(past), 2)
    kv = KVCache([(k, k)], torch.tensor(past))
    return DecodeState(x, torch.tensor(x)[None], bs, len(x), bs, be, step, kv=kv)


def test_layout_hand():
    s = state_for(np.array([0, 1, 31, 31, 31, 9, 6, 7]), 2, 6, "dual", 1)
    plan = DraftPlan([], [make_chain_tree(Gap(2, 4, 1, 5), -1, 5, 9, [20, 21])])
    c = dict(
        cache="dual",
        mask_id=31,
        perf=dict(fast_layout=True),
        debug=dict(check_invariants=True),
    )
    a = layout.build_layout(s, plan, c)
    assert a.position_ids.tolist() == [[2, 3, 4, 5, 4, 3, 3, 2]]
    assert a.logits_rows.tolist() == [0, 1, 2, 5, 7]
    assert [r.nonzero().flatten().tolist() for r in a.attn_mask[0, 0]] == [
        list(range(8))
    ] * 4 + [
        [0, 1, 2, 3, 4, 5, 7, 8],
        [0, 1, 2, 3, 4, 7, 8, 9],
        [0, 1, 2, 3, 4, 7, 8, 10],
        [0, 1, 2, 3, 7, 8, 10, 11],
    ]
    for change, error in [
        ("absent", RuntimeError),
        ("length", AssertionError),
        ("mask", AssertionError),
        ("position", AssertionError),
    ]:
        st, p = deepcopy((s, plan))
        if change == "absent":
            st.kv = None
        if change == "length":
            st.kv.layers = [(torch.zeros(1, 2), torch.zeros(1, 2))]
        if change == "mask":
            p.trees[0].nodes[0].tok = 31
        if change == "position":
            p.trees[0].nodes[0].pos = 10
        with pytest.raises(error):
            layout.build_layout(st, p, c)


def test_layout_random():
    rng = np.random.default_rng(92)
    c = load_config(SYS, ["model.mask_id=31", "debug.check_invariants=true"], ROOT)
    d = _make_drafter(SimpleNamespace(config=SimpleNamespace(vocab_size=32)), c)
    hits = 0
    for i in range(160):
        mode = ["none", "prefix", "dual", "dual", "dual", "dual", "dual", "dual"][i % 8]
        c["decode"]["cache"] = mode
        c["debug"]["check_invariants"] = True
        step = int(i % 8 != 2)
        bs = int(rng.integers(1, 6))
        be = bs + int(rng.integers(4, 33))
        x = np.ones(be + int(rng.integers(0, 6)), dtype=np.int64)
        x[bs:be] = rng.choice([31, 31, 31, 31, 4], be - bs)
        s = state_for(x, bs, be, mode, step)
        d.config["max_extra_tokens"] = int(rng.integers(1, 17)) * 2
        for pos in range(bs, be):
            d.prev.set(pos, range(8), [0.1] * 8)
        plan = d.prepare(s)
        kind = "ours"
        if i % 8 == 3:
            kind = "simsd_chain"
            plan.trees = [
                t for t in plan.trees if all(len(n.children) <= 1 for n in t.nodes)
            ]
        if i % 8 == 4:
            plan.trees = []
        if kind == "simsd_chain" and plan.trees:
            # Existing chain visibility violates I3. Preserve and compare the failure.
            for build in [layout.build_layout_reference, layout.build_layout]:
                with pytest.raises(AssertionError, match="I3 simsd"):
                    build(s, deepcopy(plan), c, kind)
        c["debug"]["check_invariants"] = kind != "simsd_chain" or not plan.trees
        ref = layout.build_layout_reference(s, deepcopy(plan), c, kind)
        with patch.object(layout, "_dual_mask", wraps=layout._dual_mask) as spy:
            a = layout.build_layout(s, deepcopy(plan), c, kind)
            assert spy.called == bool(
                step and mode == "dual" and kind == "ours" and plan.trees
            )
            hits += spy.call_count
        for key, v in vars(ref).items():
            other = getattr(a, key)
            if torch.is_tensor(v):
                assert (
                    v.device == other.device
                    and v.dtype == other.dtype
                    and torch.equal(v, other)
                )
            elif key == "past_kv":
                assert v is other
            else:
                assert v == other
    assert hits > 20


@pytest.mark.parametrize("alpha", [0.2, 1.0])
def test_tables(alpha):
    rng = np.random.default_rng(38)
    a, b = [
        NeighborTables(64, 8, 63, table_update="ema", ema_new_weight=alpha, fast_ema=f)
        for f in [False, True]
    ]
    for _ in range(205):
        batch = [
            (
                name,
                row,
                rng.choice(64, 16, replace=False)[::2],
                rng.choice([0, 0.1, 0.1, 0.5, 1], 16).astype("f")[::2],
            )
            for name in ["S", "Pd"]
            for row in [1, 2, 3, 3]
        ]
        batch.append(("Pd", 5, np.arange(8), np.zeros(8, "f")))
        a.write_scored_batch(batch)
        b.write_scored_batch(iter(batch))
        assert table_digest(a) == table_digest(b)
    ids = np.arange(8)
    p = np.ones(8, "f")
    for bad in [
        ("S", 63, ids, p),
        ("X", 4, ids, p),
        ("Pd", 64, ids, p),
        ("S", 1, ids - 1, p),
        ("S", 2, ids + 60, p),
        ("S", 2, ids * 0, p),
    ] + [("Pd", 3, ids, p * v) for v in [np.nan, np.inf, -1, 2]]:
        errors = []
        for t in [a, b]:
            before = table_digest(t)
            with pytest.raises((IndexError, ValueError)) as exc:
                t.write_scored_batch([("S", 54, ids, p), bad])
            errors.append((exc.type, str(exc.value)))
            assert table_digest(t) == before
        assert errors[0] == errors[1]


def test_hand_ema():
    for k in [3, 8]:
        t = NeighborTables(64, k, 63, table_update="ema", fast_ema=True)
        t.S[5, :2] = [10, 20]
        t.S_acc[5, :2] = [0.7, 0.3]
        ids = np.array([20, 30, 40, 41, 42, 43, 44, 45])[:k]
        t.write_scored_batch([("S", 5, ids, np.array([0.1, 0.9] + [0] * (k - 2), "f"))])
        assert t.S[5, :3].tolist() == [10, 20, 30]
        np.testing.assert_allclose(t.S_acc[5, :3], [0.56, 0.26, 0.18], atol=1e-6)
        np.testing.assert_allclose(
            t.S_prob[5, :3], [0.41242562, 0.30553241, 0.28204197], atol=1e-6
        )
        t.write_scored_batch([("S", 5, ids, (ids == 30).astype("f"))])
        assert t.S[5, :3].tolist() == [10, 30, 20]
        np.testing.assert_allclose(t.S_acc[5, :3], [0.448, 0.344, 0.208], atol=1e-6)
    prev = PrevMarginals(fast_ema=True)
    p = np.ones(8, "f")
    prev.set(0, ids, p)
    ids[:] = 0
    p[:] = 0
    prev.get(0).tok[:] = 0
    prev.get(0).p[:] = 0
    assert prev.get(0).tok[0] == 20 and prev.get(0).p[0] == 1


class Tokenizer:
    def decode(self, tokens, **kw):
        return str(tokens)


class Controlled:
    config = SimpleNamespace(vocab_size=32)

    def __init__(self, accept=False):
        self.calls = []
        self.accept = accept

    def __call__(
        self,
        input_ids,
        position_ids,
        logits_rows,
        attn_mask,
        past_key_values,
        use_cache,
    ):
        self.calls.append(input_ids.tolist())
        logits = torch.zeros(len(logits_rows), 32, device=input_ids.device)
        pos = position_ids[0, logits_rows]
        logits[:, 2] = 5.1
        if self.accept:
            logits[logits_rows >= 6, 2] = 11
        else:
            logits[pos % 3 == 0, 2] = 11
            logits[pos == 12, 30] = 25
        k = position_ids.float().view(1, 1, -1, 1)
        return SimpleNamespace(
            logits=logits, attn_key_values=[(k, k)] if use_cache else None
        )


def tiny(device="cpu"):
    return load_config(
        SYS,
        [
            "model.mask_id=31",
            "model.device=" + device,
            "decode.gen_length=18",
            "decode.block_length=6",
        ],
        ROOT,
    )


def check_commit(device):
    c = tiny(device)
    c["drafter"]["enabled"] = False
    expected = None
    for fast in [False, True]:
        for skip, hook, debug in [
            (False, False, False),
            (True, False, False),
            (True, True, False),
            (True, False, True),
        ]:
            model = Controlled()
            c["perf"].update(skip_commit_upload=skip, fast_layout=fast)
            c["debug"]["check_invariants"] = debug

            def inspect(s, p, commits):
                assert s.x.tolist() == s.x_gpu[0].tolist()

            copies = []
            original = torch.Tensor.index_copy_

            def copy(self, *args):
                copies.append(1)
                return original(self, *args)

            with (
                patch.object(torch.Tensor, "index_copy_", copy),
                patch.object(torch, "as_tensor", wraps=torch.as_tensor) as spy,
            ):
                _, metrics, ids = generate(
                    model,
                    [1, 3],
                    c,
                    Tokenizer(),
                    {30},
                    30,
                    step_hook=inspect if hook else None,
                    return_token_ids=True,
                )
            uploads = sum(
                isinstance(call.args[0], np.ndarray) and call.args[0].size != 20
                for call in spy.call_args_list
            )
            assert uploads == 2 * len(copies)
            assert len(copies) == (
                0
                if device.startswith("cuda") and skip and not hook and not debug
                else metrics["nfe"]
            )
            assert (
                metrics["n_committed"] == 12
                and metrics["nfe"] < 12
                and ids[12:] == [30] * 6
            )
            if expected is None:
                expected = (model.calls, ids)
            assert expected == (model.calls, ids)


def test_commit_cpu():
    check_commit("cpu")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_commit_cuda():
    check_commit(os.environ.get("LLADA_DEVICE", "cuda:0"))


def small(kind="llama", group=1, fp=True):
    torch.manual_seed(9)
    return llada.LLaDAModel(
        ModelConfig(
            d_model=16,
            n_heads=2,
            n_kv_heads=2,
            n_layers=4,
            mlp_hidden_size=32,
            vocab_size=32,
            embedding_size=32,
            activation_type=ActivationType.silu,
            block_type=kind,
            block_group_size=group,
            rope=True,
            rope_full_precision=fp,
            max_sequence_length=640,
            attention_dropout=0.0,
            residual_dropout=0.0,
            init_device="cpu",
        )
    ).eval()


def compare(a, b):
    for x, y in zip(
        [a.logits] + [t for pair in a.present for t in pair],
        [b.logits] + [t for pair in b.present for t in pair],
    ):
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("cols", [608, 613])
@torch.inference_mode()
def test_bias(cols):
    m = small()
    x = torch.arange(8)[None]
    rows = x[0]
    kv = KVCache(
        [
            (torch.randn(1, 2, cols - 8, 8), torch.randn(1, 2, cols - 8, 8))
            for _ in range(4)
        ],
        torch.arange(cols - 8),
    )
    for mask in [
        torch.rand(1, 1, 8, cols) > 0.5,
        torch.rand(1, 1, 8, cols) > 0.2,
        None,
    ]:
        original = mask.clone() if mask is not None else None
        args = (m, x, x, mask, kv, True, rows)
        ref = model_forward(*args)
        with (
            patch.object(llada, "_prepare_bias", wraps=llada._prepare_bias) as prep,
            patch.object(
                llada.F,
                "scaled_dot_product_attention",
                wraps=llada.F.scaled_dot_product_attention,
            ) as spy,
        ):
            compare(ref, model_forward(*args, reuse_mask_bias=True))
            assert prep.call_count == int(mask is not None)
            biases = [c.kwargs["attn_mask"] for c in spy.call_args_list]
            assert len(biases) == 4 and all(b is biases[0] for b in biases)
            b = biases[0]
            if mask is None:
                assert b is None
            else:
                assert torch.equal(mask, original) and b.shape == mask.shape
                assert b.stride()[-2:] == ((cols + 7) // 8 * 8, 1)
                assert (b[mask] == 0).all() and torch.isneginf(b[~mask]).all()
        compare(ref, model_forward(*args))
    original = torch.ones(1, 1, 8, cols, dtype=torch.bool)
    for bad in [original.float(), original[..., 1:]]:
        with pytest.raises(ValueError):
            model_forward(m, x, x, bad, kv, False, rows)
        with pytest.raises(ValueError):
            m(x, attn_mask=bad, past_key_values=kv.layers, reuse_mask_bias=True)
    with pytest.raises(ValueError):
        m(x, attention_bias=original)


@pytest.mark.parametrize("kind", ["llama", "sequential"])
@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("fp", [True, False])
@torch.inference_mode()
def test_rope(kind, group, fp):
    m = small(kind, group, fp)
    x = torch.arange(8)[None]
    kv = KVCache(
        [(torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)) for _ in range(4)],
        torch.arange(4),
    )
    pos = torch.tensor([[2, 3, 4, 5, 4, 3, 3, 2]])
    original = torch.Tensor.index_select
    gathers = []

    def select(self, dim, idx):
        if self.shape == (640, 8) and dim == 0:
            gathers.append(idx.tolist())
        return original(self, dim, idx)

    for past in [None, kv]:
        for p in [pos, pos + 3]:
            args = (m, x, p, None, past, True, x[0])
            with patch.object(torch.Tensor, "index_select", select):
                gathers.clear()
                ref = model_forward(*args)
                assert gathers == [p[0].tolist()] * 16
                gathers.clear()
                compare(ref, model_forward(*args, reuse_rope=True))
                assert gathers == [p[0].tolist()] * 2
    emb = llada.RotaryEmbedding(m.config, llada.BufferCache())
    q = torch.randn(1, 2, 8, 8)
    out = emb(q, q, pos, pos + 1, shared=llada._ForwardReuse(False, True))
    assert not torch.equal(*out)
    torch.testing.assert_close(out, emb(q, q, pos, pos + 1))


@pytest.mark.parametrize("reset", [False, True])
def test_warm(reset):
    model = Controlled(True)
    c = tiny()
    c["drafter"]["reset_tables_per_sample"] = reset
    traces = []
    for fast in [False, True]:
        c["perf"]["fast_ema"] = fast
        warm = _make_drafter(model, c)
        generate(model, [1, 3], c, Tokenizer(), set(), 30, drafter=warm)
        d = _make_drafter(model, c)
        d.tables = warm.tables.clone()
        d.initial_tables = d.tables.clone()
        trace = []
        old = NeighborTables._write_scored_fast
        hits = []

        def counted(t, batch):
            success = old(t, batch)
            hits.append(success)
            return success

        with patch.object(NeighborTables, "_write_scored_fast", counted):
            for i in range(2):
                hits.clear()

                def check(s, p, commits):
                    trace.append(
                        (
                            table_digest(d.tables),
                            commits,
                            [
                                (j, v.tok.tolist(), v.p.tolist())
                                for j, v in d.prev._values.items()
                            ],
                        )
                    )

                prepare = d.prepare

                def inspect(s):
                    if not s.nfe:
                        assert not d.prev._values
                        if not i or reset:
                            assert table_digest(d.tables) == table_digest(warm.tables)
                    plan = prepare(s)
                    trace.append(deepcopy(plan))
                    return plan

                with patch.object(d, "prepare", inspect):
                    generate(
                        model,
                        [1, 3 + i],
                        c,
                        Tokenizer(),
                        set(),
                        30,
                        drafter=d,
                        step_hook=check,
                    )
                assert bool(hits) == fast and all(hits)
            hits.clear()
            generate(model, [1, 3], c, Tokenizer(), set(), 30)
            assert bool(hits) == fast
        traces.append(trace)
    assert traces[0] == traces[1]


@pytest.mark.parametrize("mode", ["none", "prefix", "dual"])
@pytest.mark.parametrize("controlled", [False, True])
def test_combinations(mode, controlled):
    m = Controlled(True) if controlled else small()
    c = tiny()
    c["decode"]["cache"] = mode
    if not controlled:
        c["drafter"]["tau_spec"] = 1.01
    results = []
    for flags in [(), *((f,) for f in PERF_FLAGS), PERF_FLAGS, ()]:
        c["perf"] = {f: True for f in flags}
        d = _make_drafter(m, c)
        commits = []
        _, metrics, ids = generate(
            m,
            [1, 3],
            c,
            Tokenizer(),
            set(),
            30,
            drafter=d,
            return_token_ids=True,
            step_hook=lambda s, p, x: commits.append((s.bs, s.step_in_block, x)),
        )
        metrics.pop("time_s")
        assert metrics["extras"] > 0
        if controlled and mode == "dual":
            assert metrics["tree_commits"] > 0
        if not controlled:
            assert metrics["tree_commits"] == 0
        results.append((commits, metrics, ids, table_digest(d.tables)))
    assert all(r == results[0] for r in results)
    if not controlled:
        c["drafter"]["enabled"] = False
        assert (
            generate(m, [1, 3], c, Tokenizer(), set(), 30, return_token_ids=True)[2]
            == ids
        )
