"""Synthetic Mix v2 dual-cache probes with optional local checkpoint and SDPA comparison."""
from __future__ import annotations

import argparse
import math
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F

from dlmsd.adapter import KVCache, model_forward
from dlmsd.decoding.engine import DecodeState, StepPredictions
from dlmsd.spec.drafter import TreeDrafter
from dlmsd.spec.layout import ExtraToken, Layout, build_layout
from dlmsd.spec.tables import TopK
from dlmsd.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 126464


def cpu_layout(state, plan, cfg):
    """Prototype specialized for validated, non-first dual steps in layout 'ours'."""
    assert state.step_in_block > 0 and state.kv is not None
    assert cfg['decode']['cache'] == 'dual' and cfg['drafter']['layout'] == 'ours'
    bs, be = state.bs, state.be
    mask_id = cfg['model']['mask_id']
    b, n = be - bs, state.N
    assert len(state.kv) == n - b and state.x_gpu.device.type == 'cpu'
    e = 2 * sum(len(tree.nodes) for tree in plan.trees)
    fed = list(range(bs, be))
    base = {p: i for i, p in enumerate(fed)}
    read = [i for i, p in enumerate(fed) if state.x[p] == mask_id]
    extra, queries = [], {}
    mask = None
    if e:
        # First N-B columns are always visible. Only the last B+E vary by path.
        mask = np.empty((b + e, n + e), dtype=np.bool_)
        mask[:, :n] = True
        mask[:, n:] = False
        for tree in plan.trees:
            for node in tree.nodes:
                j = len(extra)
                node.d_slot, node.q_slot = j, j + 1
                extra.append(ExtraToken('d', tree.tid, node.idx, node.pos, node.tok, node.depth))
                extra.append(ExtraToken('q', tree.tid, node.idx, node.target, mask_id, node.depth))
                r = b + j
                queries[tree.tid, node.idx] = r + 1
                read.append(r + 1)
                # Consecutive absolute positions, for both directions.
                lo, hi = sorted((tree.start_pos, node.pos))
                assert bs <= lo <= hi < be and bs <= node.target < be
                assert hi - lo + 1 == len(node.path) and node.tok != mask_id
                mask[r:r+2, n-b+lo-bs:n-b+hi-bs+1] = False
                for a in node.path:
                    mask[r:r+2, n+tree.nodes[a].d_slot] = True
                mask[r+1, n-b+node.target-bs] = False
                mask[r+1, n+j+1] = True
        mask = torch.from_numpy(mask)[None, None]
    ids = state.x[bs:be].tolist() + [x.token for x in extra]
    pos = fed + [x.position for x in extra]
    return Layout(
        input_ids=torch.tensor([ids]), position_ids=torch.tensor([pos]),
        attn_mask=mask, past_kv=state.kv, logits_rows=torch.tensor(read, dtype=torch.long),
        logits_index={r: i for i, r in enumerate(read)}, base_rows=base, q_rows=queries,
        simsd_rows={}, tree_nodes={t.tid: t.nodes for t in plan.trees},
        cache_rows=None, cache_positions=None, fed_positions=fed, extras=extra,
        layout='ours', past_positions=state.kv.positions, mask_id=mask_id, bs=bs, be=be,
    )


def check_layout(state, plan, cfg):
    ref = build_layout(state, plan, cfg)
    slots = [(n.d_slot, n.q_slot) for t in plan.trees for n in t.nodes]
    out = cpu_layout(state, plan, cfg)
    assert slots == [(n.d_slot, n.q_slot) for t in plan.trees for n in t.nodes]
    for key, a in vars(ref).items():
        b = getattr(out, key)
        if torch.is_tensor(a):
            assert a.dtype == b.dtype and torch.equal(a, b), key
        else:
            assert a is b or a == b, key
    return ref


def check_split(layout):
    """FP32 numerical oracle, not a performance implementation."""
    mask = layout.attn_mask
    c, m = len(layout.past_positions), layout.input_ids.shape[1]
    assert c > 0 and mask[..., :c].all()
    assert (mask.sum(-1) == c + len(layout.fed_positions)).all()
    q = torch.randn(1, 2, m, 64)
    k, v = torch.randn(2, 1, 2, c + m, 64).unbind()
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    left = scores[..., :c]
    right = scores[..., c:].masked_fill(~mask[..., c:], -torch.inf)
    a, b = (torch.logsumexp(x, -1, keepdim=True) for x in (left, right))
    w = torch.sigmoid(a - b)
    out = w * (left.softmax(-1) @ v[..., :c, :]) + (1-w) * (right.softmax(-1) @ v[..., c:, :])
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    return (out-ref).abs().max().item()


def make_case(cfg, drafter, n, known, rng):
    bs, be = 96, 128
    mask_id = cfg['model']['mask_id']
    x = np.full(n, mask_id, dtype=np.int64)
    x[:bs] = rng.integers(1, 500, bs)
    for i in known:
        x[bs+i] = rng.integers(1, 500)
    past = torch.cat([torch.arange(bs), torch.arange(be, n)])
    state = DecodeState(x, torch.from_numpy(x)[None], bs, n, bs, be, 1, kv=KVCache([], past))
    drafter.reset_sample()

    def top():
        ids = rng.choice(4096, 8, replace=False).astype(np.int64) + 1
        return TopK(ids, np.array([.85, .05, .03, .02, .01, .009, .008, .007], np.float32))

    base = {p: top() for p in range(bs, be) if x[p] == mask_id}
    for p, row in base.items():
        drafter.prev.set(p, row.tok, row.p)
    plan = drafter.prepare(state)
    pred = StepPredictions(base, {(t.tid, u.idx): top() for t in plan.trees for u in t.nodes})
    return state, plan, pred


def cpu_us(fn, iters):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(iters):
        start = perf_counter_ns()
        fn()
        samples.append((perf_counter_ns() - start) / 1000)
    return round(median(samples), 1)


@contextmanager
def efficient_sdp(enabled):
    """Override only the efficient backend, including when model init disabled it."""
    backend = torch.backends.cuda
    old = backend.mem_efficient_sdp_enabled()
    try:
        backend.enable_mem_efficient_sdp(enabled)
        yield
    finally:
        backend.enable_mem_efficient_sdp(old)


def cuda_probe(layout, iters, compare=False):
    """One layer, hot synthetic buffers. Compare shapes, masks and selected SDPA ops."""
    mask = layout.attn_mask.cuda()
    m, length = mask.shape[-2:]
    b, n = len(layout.fed_positions), len(layout.past_positions) + len(layout.fed_positions)
    opts = dict(device='cuda', dtype=torch.bfloat16)
    q = torch.randn(1, m, 32, 128, **opts).transpose(1, 2)
    k, v = torch.randn(2, 1, 32, length, 128, **opts).unbind()
    bias = torch.zeros(mask.shape, **opts).masked_fill_(~mask, -torch.inf)
    all_true = torch.ones_like(mask)
    cases = {
        'base': (q[:, :, :b], k[:, :, :n], v[:, :, :n], None),
        'extra_none': (q, k, v, None),
        'extra_all': (q, k, v, all_true),
        'extra_bool': (q, k, v, mask),
        'extra_bias': (q, k, v, bias),
    }
    print('CUDA SDPA per layer, median us over 7 batches, Q/K', m, length)
    if compare:
        cases = {key: cases[key] for key in ('base', 'extra_bool', 'extra_bias')}
    for label, args in cases.items():
        for enabled in ((False, True) if compare else (torch.backends.cuda.mem_efficient_sdp_enabled(),)):
            with efficient_sdp(enabled):
                time_sdpa(label, args, iters, enabled)


def time_sdpa(label, args, iters, enabled):
    if enabled and label == 'extra_bool':
        params = torch.backends.cuda.SDPAParams(*args, 0.0, False, False)
        print('efficient eligible', torch.backends.cuda.can_use_efficient_attention(params, debug=True))
    with torch.cuda.device(args[0].device):
        for _ in range(10):
            F.scaled_dot_product_attention(*args)
        torch.cuda.synchronize()
        samples = []
        for _ in range(7):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                F.scaled_dot_product_attention(*args)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / iters)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            F.scaled_dot_product_attention(*args)
        ops = [e.key for e in prof.key_averages() if '_scaled_dot_product' in e.key]
        print(label, 'efficient_allowed', enabled, round(median(samples), 2), ops)


def readout(logits, mask_id, k):
    """Mirror engine.py through GPU packing, excluding the transfer to host."""
    logits = logits.float()
    logits[:, mask_id] = -torch.inf
    lp = F.log_softmax(logits, dim=-1)
    scores, ids = lp.topk(k, dim=-1)
    best, tok = lp.max(dim=-1)
    pos = ids.eq(tok.unsqueeze(1)).long().argmax(dim=1)
    rows = torch.arange(ids.shape[0], device=ids.device)
    ids[rows, pos] = ids[:, 0].clone()
    scores[rows, pos] = scores[:, 0].clone()
    scores[:, 0], ids[:, 0] = best, tok
    return torch.cat((ids.float(), scores.exp()), dim=-1)


def replay_cases(model, state, layout, device):
    """Fixed real KV and fixed unresolved rows. B is an invalid decode, used only for timing."""
    x = torch.as_tensor(state.x.copy(), device=device)[None]
    x[:, state.bs:] = layout.mask_id
    prefill = model_forward(model, x, torch.arange(state.N, device=device)[None],
                            None, None, True, torch.tensor([state.bs], device=device))
    past = layout.past_positions
    kv = KVCache.from_present(prefill.present, past, past)
    b = len(layout.fed_positions)
    ids, pos = layout.input_ids.to(device), layout.position_ids.to(device)
    mask, rows = layout.attn_mask.to(device), layout.logits_rows.to(device)
    base = rows[:len(rows)-len(layout.q_rows)]

    def run(width, attn, selected, k=0):
        result = model_forward(model, ids[:, :width], pos[:, :width], attn, kv, False, selected)
        return readout(result.logits, layout.mask_id, k) if k else result.logits

    m = ids.shape[1]
    return {
        'A_base': lambda: run(b, None, base),
        'B_extra_none': lambda: run(m, None, base),
        'C_extra_bool': lambda: run(m, mask, base),
        'D_all_logits': lambda: run(m, mask, rows),
        'E_all_k8': lambda: run(m, mask, rows, 8),
        'F_base_k1': lambda: run(b, None, base, 1),
        'G_base_k8': lambda: run(b, None, base, 8),
    }


def compare_predictions(off, on, n_base):
    """Compare the packed top-8 predictions, including threshold and tie sensitivity."""
    if not torch.isfinite(off).all() or not torch.isfinite(on).all():
        raise ValueError('Non-finite packed prediction')
    for name, rows in [('base', slice(0, n_base)), ('q', slice(n_base, None))]:
        a, b = off[rows], on[rows]
        flips = {tau: int(((a[:, 8] >= tau) != (b[:, 8] >= tau)).sum()) for tau in (0.8, 0.9)}
        print(name, 'rows', len(a), 'top1_changed', int((a[:, 0] != b[:, 0]).sum()),
              'top8_order_changed', int((a[:, :8] != b[:, :8]).any(1).sum()),
              'max_abs_conf_delta', float((a[:, 8] - b[:, 8]).abs().max()),
              'threshold_flips', flips)
    print('base fallback position changed', bool(off[:n_base, 8].argmax() != on[:n_base, 8].argmax()))


def compare_model_sdp(cases, n_base, iters):
    """Interleave the same model and KV with efficient attention allowed and disabled."""
    trials = {'tree_off': ('E_all_k8', False), 'tree_on': ('E_all_k8', True),
              'base_off': ('F_base_k1', False), 'base_on': ('F_base_k1', True)}
    results = {}
    for key, (case, enabled) in trials.items():
        with efficient_sdp(enabled):
            for _ in range(4):
                cases[case]()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                out = cases[case]()
            results[key] = out.cpu()
            print(key, 'model SDPA', {e.key: e.count for e in prof.key_averages()
                                       if '_scaled_dot_product' in e.key})
    compare_predictions(results['tree_off'], results['tree_on'], n_base)
    print('base K1 unchanged', torch.equal(results['base_on'], results['base_off']))
    events = {key: [] for key in trials}
    rng = np.random.default_rng(321)
    torch.cuda.synchronize()
    for _ in range(iters):
        for key in rng.permutation(list(trials)):
            case, enabled = trials[key]
            with efficient_sdp(enabled):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                cases[case]()
                end.record()
                events[key].append((start, end))
    torch.cuda.synchronize()
    times = {key: np.array([a.elapsed_time(b) for a, b in pairs]) for key, pairs in events.items()}
    for key, values in times.items():
        print(key, 'ms p50/p90', np.round(np.percentile(values, [50, 90]), 3).tolist())
    print('paired median tree ms saved', round(float(np.median(times['tree_off']-times['tree_on'])), 3))
    print('on: tree/base p50 ratio', round(float(np.median(times['tree_on'])/np.median(times['base_on'])), 4))


def model_probe(model, state, layout, iters, compare=False):
    cases = replay_cases(model, state, layout, 'cuda')
    if compare:
        return compare_model_sdp(cases, len(layout.logits_rows)-len(layout.q_rows), iters)
    for _ in range(4):
        for run in cases.values():
            run()
    torch.cuda.synchronize()
    samples = {key: [] for key in cases}
    rng = np.random.default_rng(321)
    for _ in range(iters):
        for name in rng.permutation(list(cases)):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            cases[name]()
            end.record()
            samples[name].append((start, end))
    torch.cuda.synchronize()
    print('Fixed-state model ms, p50/p90 including launches, excluding host transfers')
    for name, events in samples.items():
        times = [start.elapsed_time(end) for start, end in events]
        print(name, np.round(np.percentile(times, [50, 90]), 3).tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=608, help='prompt plus generation length')
    parser.add_argument('--iters', type=int, default=100)
    parser.add_argument('--cuda', type=int, help='optional CUDA device index for synthetic SDPA')
    parser.add_argument('--compare-sdp', action='store_true',
                        help='interleave efficient SDPA off/on after model load (PyTorch 2.6)')
    parser.add_argument('--checkpoint', type=Path, help='optional local LLaDA-8B directory for CUDA replay')
    args = parser.parse_args()
    if args.n < 128 or args.iters < 1:
        parser.error('use n >= 128 and iters >= 1')
    if args.compare_sdp and args.cuda is None:
        parser.error('--compare-sdp requires --cuda DEVICE')
    model = None
    if args.checkpoint is not None and (args.cuda is None or not args.checkpoint.is_dir()):
        parser.error('--checkpoint needs a local directory and --cuda DEVICE')
    if args.cuda is not None:
        torch.cuda.set_device(args.cuda)
        print(torch.cuda.get_device_name(), torch.version.cuda)
        if args.checkpoint is not None:
            from dlmsd.models.llada.configuration_llada import LLaDAConfig
            from dlmsd.models.llada.modeling_llada import LLaDAModelLM
            model = LLaDAModelLM.from_pretrained(
                str(args.checkpoint), local_files_only=True,
                config=LLaDAConfig.from_pretrained(str(args.checkpoint), local_files_only=True),
                torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            ).cuda().eval()
        print('SDPA before probe: flash', torch.backends.cuda.flash_sdp_enabled(),
              'efficient', torch.backends.cuda.mem_efficient_sdp_enabled(),
              'math', torch.backends.cuda.math_sdp_enabled())
    torch.manual_seed(123)
    torch.set_num_threads(1)
    rng = np.random.default_rng(123)
    print('torch', torch.__version__, 'numpy', np.__version__, 'N', args.n)
    cfg = load_config('configs/methods/ours_mix_v2.yaml', [], ROOT)
    drafter = TreeDrafter(VOCAB, cfg['drafter'], cfg['model']['mask_id'])
    print('CPU medians in us, fixed synthetic states. Excludes model, transfers and tokenizer.')
    for known in (list(range(30)), [0], [31], [10, 21]):
        state, plan, pred = make_case(cfg, drafter, args.n, known, rng)
        layout = check_layout(state, plan, cfg)
        err = check_split(layout)
        # Match the first path so that accept also exercises deep walks.
        first = plan.trees[0]
        seed = {first.start_pos: (first.nodes[0].tok, 'base')}
        for tree in plan.trees:
            for node in tree.nodes:
                if node.children:
                    pred.q[tree.tid, node.idx].tok[:] = np.arange(8) + next(iter(node.children))
        # Fixed observations. Time update last, as it also modifies the tables.
        tasks = (
            lambda: drafter.prepare(state),
            lambda: build_layout(state, plan, cfg),
            lambda: cpu_layout(state, plan, cfg),
            lambda: drafter.accept(plan, pred, seed.copy()),
            lambda: drafter.update(state, plan, pred),
        )
        print('E  prepare  layout  cpu_layout  accept  update  split_max_abs')
        print(len(layout.extras), *(cpu_us(f, args.iters) for f in tasks), f'{err:.2g}')
    if args.cuda is not None:
        # Hold the base state, tree prefix and number of base readouts fixed across budgets.
        drafter = TreeDrafter(VOCAB, cfg['drafter'], cfg['model']['mask_id'])
        state, _, _ = make_case(cfg, drafter, args.n, [10, 21], rng)
        for budget in (16, 32, 48, 64, 96):
            drafter.config['max_extra_tokens'] = budget
            layout = check_layout(state, drafter.prepare(state), cfg)
            print('GPU sweep E', len(layout.extras), 'base readouts', len(layout.logits_rows)-len(layout.q_rows))
            cuda_probe(layout, args.iters, args.compare_sdp)
            if model is not None:
                model_probe(model, state, layout, args.iters, args.compare_sdp)
    count = 0
    for template in ('chain4', 'root6', 'small8', 't16'):
        cfg = load_config('configs/methods/ours_mix_v2.yaml', ['drafter.template='+template], ROOT)
        drafter = TreeDrafter(VOCAB, cfg['drafter'], cfg['model']['mask_id'])
        for k in range(32):
            drafter.config['max_extra_tokens'] = int(rng.integers(1, 97))
            state, plan, _ = make_case(cfg, drafter, args.n, rng.choice(32, k, replace=False), rng)
            check_layout(state, plan, cfg)
            count += 1
    print(count, 'additional randomized layout comparisons passed')


if __name__ == '__main__':
    main()
