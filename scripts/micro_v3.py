"""Paired CPU measurements on one fork5 and several fork5 trees."""

from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from dlmsd.adapter import KVCache
from dlmsd.decoding.engine import DecodeState, StepPredictions
from dlmsd.eval.runner import table_digest
from dlmsd.spec.layout import build_layout
from dlmsd.spec.drafter import TreeDrafter
from dlmsd.spec.tables import TopK
from dlmsd.utils.config import load_config


def measure(funcs):
    samples = [[], []]
    for i in range(330):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            funcs[j]()
            elapsed = perf_counter_ns() - start
            if i >= 30:
                samples[j].append(elapsed / 1000)
    return [
        dict(median_us=float(np.median(x)), p90_us=float(np.percentile(x, 90)))
        for x in samples
    ]


def bench(multi):
    cfg = load_config(
        "configs/methods/ours_mix_v2_sys.yaml",
        ["model.mask_id=127"],
        Path(__file__).resolve().parents[1],
    )
    bs = 86
    x = np.full(598, 127, np.int64)
    x[:bs] = 1
    if multi:
        x[[94, 105]] = 3
    kv = KVCache([], torch.tensor(list(range(bs)) + list(range(bs + 32, len(x)))))
    state = DecodeState(x, torch.tensor(x)[None], bs, len(x), bs, bs + 32, 1, kv=kv)
    conf = [deepcopy(cfg) for _ in range(2)]
    conf[0]["perf"] = {}
    ds = [TreeDrafter(128, cfg["drafter"], 127, fast_ema=f) for f in (False, True)]
    top = TopK(np.arange(10, 18), np.arange(8, 0, -1, dtype=np.float32) / 36)
    for d in ds:
        for p in range(bs, bs + 32):
            d.prev.set(p, top.tok, top.p)
    plans = [d.prepare(state) for d in ds]
    plan = plans[0]
    assert plan == plans[1] and len(plan.trees[0].nodes) == 5
    assert (len(plan.trees) > 1) == multi
    preds = StepPredictions(
        {p: top for p in range(bs, bs + 32) if x[p] == 127},
        {(t.tid, n.idx): top for t in plan.trees for n in t.nodes},
    )
    assert len({(t.dir, n.tok) for t in plan.trees for n in t.nodes}) < len(preds.q)
    layouts = measure(
        [lambda i=i: build_layout(state, plans[i], conf[i]) for i in range(2)]
    )
    updates = measure(
        [lambda i=i: ds[i].update(state, plans[i], preds) for i in range(2)]
    )
    assert table_digest(ds[0].tables) == table_digest(ds[1].tables)
    return dict(
        trees=len(plan.trees), extras=len(preds.q) * 2, layout=layouts, update=updates
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                pairs=300,
                warmup=30,
                threads=torch.get_num_threads(),
                single=bench(False),
                multiple=bench(True),
            ),
            indent=2,
        )
    )
