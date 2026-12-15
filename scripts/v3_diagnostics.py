"""Instrumentation for separate correctness and event runs only."""

from __future__ import annotations
import json
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np
import torch
from dlmsd.eval import runner
from dlmsd.decoding import engine
from dlmsd.adapter import model_forward, KVCache
from dlmsd.spec import layout
from dlmsd.spec.tables import NeighborTables
from dlmsd.spec.tree import DraftPlan
from dlmsd.models.llada import modeling_llada as llada


def call(model, inputs, c):
    return model_forward(
        model,
        inputs.input_ids,
        inputs.position_ids,
        inputs.attn_mask,
        inputs.past_kv,
        inputs.cache_rows is not None,
        inputs.logits_rows,
        reuse_mask_bias=c["perf"]["reuse_mask_bias"],
        reuse_rope=c["perf"]["reuse_rope"],
    )


def read(logits, mask):
    x = logits.float().clone()
    x[:, mask] = -torch.inf
    p = x.log_softmax(-1)
    scores, ids = p.topk(8)
    best, token = p.max(-1)
    # Same max tie handling as generate.
    idx = (ids == token[:, None]).long().argmax(1)
    row = torch.arange(len(ids), device=ids.device)
    ids[row, idx] = ids[:, 0].clone()
    scores[row, idx] = scores[:, 0].clone()
    ids[:, 0] = token
    scores[:, 0] = best
    return ids, scores.exp()


@torch.inference_mode()
def fixed(out, model, configs, prompt):
    c = configs.get("T0", next(iter(configs.values())))
    device = c["model"]["device"]
    mask = c["model"]["mask_id"]
    layers = model.config.n_layers
    for n in [598, 603]:
        bs = n - 512
        x = np.full(n, mask, dtype=np.int64)
        x[:bs] = np.resize(prompt, bs)
        s = engine.DecodeState(
            x, torch.tensor(x, device=device)[None], bs, n, bs, bs + 32
        )
        empty = DraftPlan([], [])
        first = layout.build_layout(s, empty, c)
        full = call(model, first, c)
        s.kv = KVCache.from_present(
            full.present, first.cache_rows, first.cache_positions
        )
        s.step_in_block = 1
        d = runner._make_drafter(model, c)
        plans = [empty]
        if d:
            ids, p = read(full.logits, mask)
            for i, (t, v) in enumerate(zip(ids.cpu().numpy(), p.cpu().numpy())):
                d.prev.set(bs + i, t, v)
            plans.append(d.prepare(s))
            assert len(plans[-1].trees[0].nodes) == 5
        for plan in plans:
            reference = layout.build_layout(s, deepcopy(plan), c)
            ref = call(model, reference, c).logits
            tokens, probs = read(ref, mask)
            # Repeat the reference first, even for a custom case order.
            ordered = sorted(configs, key=lambda name: configs[name] is not c)
            for name in ordered:
                config = configs[name]
                if plan.trees and name.startswith("B"):
                    continue
                inputs = layout.build_layout(s, deepcopy(plan), config)
                assert inputs.past_kv is reference.past_kv
                for field in ("input_ids", "position_ids", "logits_rows", "attn_mask"):
                    a, b = getattr(reference, field), getattr(inputs, field)
                    assert (a is b) or torch.equal(a, b)
                counts = Counter()
                original = torch.Tensor.index_select

                def select(t, dim, idx):
                    if t.ndim == 2 and dim == 0 and t.shape[1] == 128:
                        counts["gathers"] += 1
                    return original(t, dim, idx)

                with (
                    patch.object(torch.Tensor, "index_select", select),
                    patch.object(
                        llada, "_prepare_bias", wraps=llada._prepare_bias
                    ) as prep,
                    torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU]
                    ) as prof,
                ):
                    actual = call(model, inputs, config).logits
                ops = {
                    e.key: e.count
                    for e in prof.key_averages()
                    if "aten::_scaled_dot_product_" in e.key
                }
                a, p = read(actual, mask)
                err = (actual.float() - ref.float()).abs().amax(-1)
                pe = (probs - p).abs().amax(-1)
                data = dict(
                    case=name,
                    Q=inputs.input_ids.shape[-1],
                    K=n + len(inputs.extras),
                    extras=len(inputs.extras),
                    ops=ops,
                    bias=prep.call_count,
                    gathers=counts["gathers"],
                    base_error=err[:32].tolist(),
                    q_error=err[32:].tolist(),
                    prob_error=pe.tolist(),
                    top1=int((a[:, 0] != tokens[:, 0]).sum()),
                    top8=int((a != tokens).sum()),
                    fallback=[int(z[:32, 0].argmax()) for z in [probs, p]],
                    thresholds=[
                        int(((p[:, 0] >= v) != (probs[:, 0] >= v)).sum())
                        for v in [0.8, 0.9]
                    ],
                )
                with (out / "fixed.jsonl").open("a") as f:
                    print(json.dumps(data), file=f)
                assert sum(ops.values()) == layers and prep.call_count == int(
                    bool(plan.trees) and config["perf"]["reuse_mask_bias"]
                )
                assert counts["gathers"] == (
                    2 if config["perf"]["reuse_rope"] else 4 * layers
                )
                assert data["fallback"][0] == data["fallback"][1] and not any(
                    data["thresholds"]
                )
                assert not data["top8"] and not err.max() and not pe.max(), data


def events(out, bundle, configs):
    model, tok, special, eos = bundle
    prompts = [
        runner._prompt_ids(tok, e, "gsm8k")
        for e in runner.load_gsm8k_train(200, 3)
        + runner.load_examples("gsm8k", "dev", 2)
    ]
    forward_times = defaultdict(list)
    for name, c in configs.items():
        d = runner._make_drafter(model, c)
        for i, prompt in enumerate(prompts):
            pairs = []

            def timed(model, x, pos, **kw):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                result = model_forward(model, x, pos, **kw)
                end.record()
                kind = (
                    "first"
                    if kw["use_cache"]
                    else "plain"
                    if kw["attn_mask"] is None
                    else "tree"
                )
                pairs.append(
                    (
                        start,
                        end,
                        kind,
                        x.shape[-1],
                        x.shape[-1] + len(kw["past_kv"] or []),
                    )
                )
                return result

            with patch.object(
                engine, "model_forward", timed if i >= 3 else model_forward
            ):
                engine.generate(model, prompt, c, tok, special, eos, drafter=d)
            with (out / "events.jsonl").open("a") as f:
                for a, b, kind, q, k in pairs:
                    forward_times[(name, kind, q, k)].append(a.elapsed_time(b))
                    print(
                        json.dumps(
                            dict(
                                case=name,
                                sample=i - 3,
                                kind=kind,
                                Q=q,
                                K=k,
                                ms=a.elapsed_time(b),
                            )
                        ),
                        file=f,
                    )

    summary = [
        dict(
            case=name,
            kind=kind,
            Q=q,
            K=k,
            n=len(times),
            median_ms=float(np.median(times)),
            p90_ms=float(np.percentile(times, 90)),
        )
        for (name, kind, q, k), times in sorted(forward_times.items())
    ]
    (out / "events_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


@contextmanager
def hit_counts():
    counts = Counter()

    def observe(owner, method, key):
        fn = getattr(owner, method)

        def wrapped(*args, **kw):
            result = fn(*args, **kw)
            if key != "ema" or result:
                counts[key] += 1
            return result

        return patch.object(owner, method, wrapped)

    with ExitStack() as stack:
        for item in [
            (layout, "_dual_mask", "layout"),
            (NeighborTables, "_write_scored_fast", "ema"),
            (torch.Tensor, "index_copy_", "mirror"),
            (llada, "_prepare_bias", "bias"),
        ]:
            stack.enter_context(observe(*item))
        yield counts
