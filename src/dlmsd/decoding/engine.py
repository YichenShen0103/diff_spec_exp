from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from dlmsd.adapter import KVCache, model_forward
from dlmsd.utils.config import perf_options
from dlmsd.spec.drafter import TreeDrafter
from dlmsd.spec.tables import TopK
from dlmsd.spec.tree import DraftPlan


@dataclass
class DecodeState:
    x: np.ndarray
    x_gpu: torch.Tensor
    prompt_len: int
    N: int
    bs: int = 0
    be: int = 0
    step_in_block: int = 0
    nfe: int = 0
    n_committed: int = 0
    kv: Optional[KVCache] = None
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepPredictions:
    base: dict[int, TopK]
    q: dict[tuple[int, int], TopK] = field(default_factory=dict)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def generate(
    model: Any,
    prompt_ids: list[int],
    config: dict[str, Any],
    tokenizer: Any,
    special_ids: set[int],
    eos_id: int,
    step_hook: Callable[
        [DecodeState, StepPredictions, dict[int, tuple[int, str]]], None
    ]
    | None = None,
    prediction_k: int = 1,
    return_token_ids: bool = False,
    drafter: TreeDrafter | None = None,
) -> tuple[str, dict[str, Any]] | tuple[str, dict[str, Any], list[int]]:
    from dlmsd.spec.layout import build_layout

    decode = config["decode"]
    model_config = config["model"]
    if decode["cache"] not in {"none", "prefix", "dual"}:
        raise ValueError(f"Unknown cache mode: {decode['cache']}")
    device = torch.device(model_config["device"])
    trace = config.get("debug", {}).get("trace")
    perf = perf_options(config)
    skip_upload = (perf["skip_commit_upload"]
                   and device.type == "cuda" and step_hook is None
                   and not config.get("debug", {}).get("check_invariants", False)
                   and decode["cache"] == "dual")
    profile = config.get("debug", {}).get("profile", False)
    profile_times = dict.fromkeys(("prepare", "layout", "forward", "readout", "accept", "update"), 0.0)
    trees_per_step: list[int] = []
    nodes_per_step: list[int] = []
    extras_per_forward: list[int] = []
    walk_lengths: list[int] = []
    segment_started = 0.0

    def record_segment(name: str) -> None:
        nonlocal segment_started
        _sync(device)
        now = time.perf_counter()
        profile_times[name] += now - segment_started
        segment_started = now

    mask_id = int(model_config["mask_id"])
    prompt_len = len(prompt_ids)
    total_length = prompt_len + int(decode["gen_length"])
    values = np.full(total_length, mask_id, dtype=np.int64)
    values[:prompt_len] = np.asarray(prompt_ids, dtype=np.int64)
    x_gpu = torch.as_tensor(values, dtype=torch.long, device=device).unsqueeze(0)
    state = DecodeState(values, x_gpu, prompt_len, total_length)
    if drafter is None and config.get("drafter", {}).get("enabled", False):
        drafter = TreeDrafter(
            int(getattr(model.config, "vocab_size")),
            config["drafter"],
            mask_id,
            fast_ema=perf["fast_ema"],
        )
    state.stats.update(
        {
            "tree_steps": 0,
            "tree_count": 0,
            "tree_nodes": 0,
            "extras": 0,
            "tree_commits": 0,
            "base_commits": 0,
        }
    )
    logits_mask_id = mask_id
    generated_device = device

    _sync(generated_device)
    started = time.perf_counter()
    if drafter is not None:
        drafter.reset_sample()
    for block_start in range(prompt_len, total_length, int(decode["block_length"])):
        state.bs = block_start
        state.be = min(block_start + int(decode["block_length"]), total_length)
        state.step_in_block = 0
        while np.any(state.x[state.bs:state.be] == mask_id):
            if profile:
                _sync(device)
                segment_started = time.perf_counter()
            plan = drafter.prepare(state) if drafter is not None else DraftPlan([], [])
            if profile:
                record_segment("prepare")
            layout = build_layout(state, plan, config)
            if profile:
                record_segment("layout")
            use_cache = layout.cache_rows is not None
            output = model_forward(
                model,
                layout.input_ids,
                layout.position_ids,
                attn_mask=layout.attn_mask,
                past_kv=layout.past_kv,
                use_cache=use_cache,
                logits_rows=layout.logits_rows,
                reuse_mask_bias=perf["reuse_mask_bias"],
                reuse_rope=perf["reuse_rope"],
            )
            state.nfe += 1
            if use_cache:
                if output.present is None:
                    raise RuntimeError("use_cache=True did not return present key/value rows")
                state.kv = KVCache.from_present(
                    output.present, layout.cache_rows, layout.cache_positions
                )
            if profile:
                record_segment("forward")

            logits = output.logits.float()
            logits[:, logits_mask_id] = -torch.inf
            log_probs = F.log_softmax(logits, dim=-1)
            requested_k = int(prediction_k)
            if drafter is not None:
                requested_k = max(
                    requested_k,
                    int(drafter.config.get("table_k", 1)),
                    int(drafter.config.get("marg_k", 1)),
                )
            top_k = min(max(1, requested_k), log_probs.shape[-1])
            top_log_probs, top_tokens = log_probs.topk(k=top_k, dim=-1)
            best_log_probs, best_tokens = log_probs.max(dim=-1)
            best_positions = top_tokens.eq(best_tokens.unsqueeze(1)).to(torch.int64).argmax(dim=1)
            row_indices = torch.arange(top_tokens.shape[0], device=device)
            top_tokens[row_indices, best_positions] = top_tokens[:, 0].clone()
            top_log_probs[row_indices, best_positions] = top_log_probs[:, 0].clone()
            top_log_probs[:, 0] = best_log_probs
            top_tokens[:, 0] = best_tokens
            top_probabilities = top_log_probs.exp()
            # Token ids fit exactly in float32 for this vocabulary; packing keeps one CPU transfer.
            packed = torch.cat((top_tokens.float(), top_probabilities), dim=-1).cpu().numpy()
            token_matrix = packed[:, :top_k].astype(np.int64)
            probability_matrix = packed[:, top_k:].astype(np.float32, copy=False)
            predictions = StepPredictions({})
            for position, row in layout.base_rows.items():
                if state.bs <= position < state.be and state.x[position] == mask_id:
                    index = layout.logits_index[row]
                    predictions.base[position] = TopK(
                        token_matrix[index], probability_matrix[index]
                    )
            if layout.layout == "ours":
                for key, row in layout.q_rows.items():
                    index = layout.logits_index[row]
                    predictions.q[key] = TopK(
                        token_matrix[index], probability_matrix[index]
                    )

            unresolved = np.asarray(sorted(predictions.base), dtype=np.int64)
            confidence = np.asarray(
                [predictions.base[int(position)].p[0] for position in unresolved],
                dtype=np.float32,
            )
            if decode["base_rule"] == "vanilla_top1":
                selected_cpu = np.asarray([int(np.argmax(confidence))], dtype=np.int64)
            elif decode["base_rule"] == "threshold":
                best_index = int(np.argmax(confidence))
                selected_cpu = np.unique(
                    np.concatenate(
                        (
                            np.asarray([best_index], dtype=np.int64),
                            np.flatnonzero(confidence >= float(decode["tau_base"])),
                        )
                    )
                )
            else:
                raise ValueError(f"Unknown base decoding rule {decode['base_rule']!r}")

            absolute = unresolved[selected_cpu]
            token_values = np.asarray(
                [predictions.base[int(position)].tok[0] for position in absolute],
                dtype=np.int64,
            )
            commits = {
                int(position): (int(token), "base")
                for position, token in zip(absolute, token_values)
            }
            if profile:
                record_segment("readout")
            state.stats["base_commits"] += len(commits)
            if drafter is not None:
                added = drafter.accept(plan, predictions, commits, walk_lengths)
                if profile:
                    record_segment("accept")
                drafter.update(state, plan, predictions)
                if profile:
                    record_segment("update")
                tree_count = len(plan.trees)
                node_count = sum(len(tree.nodes) for tree in plan.trees)
                trees_per_step.append(tree_count)
                nodes_per_step.append(node_count)
                extras_per_forward.append(len(layout.extras))
                state.stats["tree_steps"] += int(bool(tree_count))
                state.stats["tree_count"] += tree_count
                state.stats["tree_nodes"] += node_count
                state.stats["extras"] += len(layout.extras)
                state.stats["tree_commits"] += len(added)
            if trace is not None:
                trace.append(dict(block=state.bs, step=state.step_in_block, commits=commits,
                                  base={p:(int(v.tok[0]), float(v.p[0])) for p,v in predictions.base.items()},
                                  q={str(p):(int(v.tok[0]), float(v.p[0])) for p,v in predictions.q.items()}))
            if step_hook is not None:
                step_hook(state, predictions, commits)
            committed_positions = np.asarray(sorted(commits), dtype=np.int64)
            committed_tokens = np.asarray(
                [commits[int(position)][0] for position in committed_positions],
                dtype=np.int64,
            )
            state.x[committed_positions] = committed_tokens
            if not skip_upload:
                committed_positions_gpu = torch.as_tensor(committed_positions, device=device, dtype=torch.long)
                committed_tokens_gpu = torch.as_tensor(committed_tokens, device=device, dtype=torch.long)
                state.x_gpu[0].index_copy_(0, committed_positions_gpu, committed_tokens_gpu)
            state.n_committed += len(committed_positions)
            state.step_in_block += 1

        block_values = state.x[state.bs:state.be]
        if decode["early_stop"] and any(int(token) in special_ids for token in block_values):
            state.x[state.be:] = eos_id
            break

    _sync(generated_device)
    elapsed = time.perf_counter() - started
    generated = state.x[prompt_len:]
    stop = next((index for index, token in enumerate(generated) if int(token) in special_ids), len(generated))
    output_text = tokenizer.decode(generated[:stop].tolist(), skip_special_tokens=True)
    metrics = {
        "nfe": state.nfe,
        "n_committed": state.n_committed,
        "n_eff": int(stop),
        "time_s": elapsed,
        **state.stats,
    }
    if drafter is not None:
        if drafter.ranking_changes:
            metrics["deep_ranking_changes"] = {
                name: dict(vars(drafter.ranking_changes[direction]))
                for name, direction in (("right", 1), ("left", -1))
            }
        metrics.update(
            trees_per_step=trees_per_step,
            internal_nodes_per_step=nodes_per_step,
            extras_per_forward=extras_per_forward,
            walk_added_histogram=dict(sorted(Counter(walk_lengths).items())),
        )
    if profile:
        metrics["profile_time_s"] = profile_times
    if return_token_ids:
        return output_text, metrics, generated.tolist()
    return output_text, metrics
