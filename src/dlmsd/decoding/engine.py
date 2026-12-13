from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from dlmsd.adapter import KVCache, model_forward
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
        )
    if drafter is not None:
        drafter.reset_sample()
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
    for block_start in range(prompt_len, total_length, int(decode["block_length"])):
        state.bs = block_start
        state.be = min(block_start + int(decode["block_length"]), total_length)
        state.step_in_block = 0
        while np.any(state.x[state.bs:state.be] == mask_id):
            plan = drafter.prepare(state) if drafter is not None else DraftPlan([], [])
            layout = build_layout(state, plan, config)
            use_cache = layout.cache_rows is not None
            output = model_forward(
                model,
                layout.input_ids,
                layout.position_ids,
                attn_mask=layout.attn_mask,
                past_kv=layout.past_kv,
                use_cache=use_cache,
                logits_rows=layout.logits_rows,
            )
            state.nfe += 1
            if use_cache:
                if output.present is None:
                    raise RuntimeError("use_cache=True did not return present key/value rows")
                state.kv = KVCache.from_present(
                    output.present, layout.cache_rows, layout.cache_positions
                )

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
            displaced_tokens = top_tokens[:, 0].clone()
            displaced_log_probs = top_log_probs[:, 0].clone()
            top_log_probs[:, 0] = best_log_probs
            top_tokens[:, 0] = best_tokens
            top_tokens[row_indices, best_positions] = displaced_tokens
            top_log_probs[row_indices, best_positions] = displaced_log_probs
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
            if drafter is not None:
                drafter.accept(plan, predictions, commits)
                drafter.update(state, plan, predictions)
                state.stats["tree_steps"] += int(bool(plan.trees))
                state.stats["tree_count"] += len(plan.trees)
                state.stats["tree_nodes"] += sum(len(tree.nodes) for tree in plan.trees)
                state.stats["extras"] += sum(len(tree.nodes) * 2 for tree in plan.trees)
                state.stats["tree_commits"] += sum(
                    owner != "base" for _, owner in commits.values()
                )
                state.stats["base_commits"] += sum(
                    owner == "base" for _, owner in commits.values()
                )
            if step_hook is not None:
                step_hook(state, predictions, commits)
            committed_positions = np.asarray(sorted(commits), dtype=np.int64)
            committed_tokens = np.asarray(
                [commits[int(position)][0] for position in committed_positions],
                dtype=np.int64,
            )
            state.x[committed_positions] = committed_tokens
            committed_positions_gpu = torch.as_tensor(
                committed_positions, device=device, dtype=torch.long
            )
            committed_tokens_gpu = torch.as_tensor(
                committed_tokens, device=device, dtype=torch.long
            )
            state.x_gpu[0].index_copy_(
                0, committed_positions_gpu, committed_tokens_gpu
            )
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
    if return_token_ids:
        return output_text, metrics, generated.tolist()
    return output_text, metrics
