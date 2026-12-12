from __future__ import annotations

import hashlib
import json
import logging
import random
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from dlmsd.adapter import model_forward
from dlmsd.decoding.engine import DecodeState, generate
from dlmsd.eval.datasets import load_examples
from dlmsd.eval.metrics import summarize_samples
from dlmsd.eval.runner import _git_state, _load_model, _prompt_ids, _score
from dlmsd.spec.gaps import Gap, find_gaps
from dlmsd.spec.layout import Layout, build_layout, check_invariants
from dlmsd.spec.tree import DraftPlan, DraftTree, TreeNode, make_chain_tree
from dlmsd.utils.seed import seed_everything


LOGGER = logging.getLogger(__name__)
_DECISION_THRESHOLDS = (0.5, 0.7, 0.9)


class SnapshotCollector:
    def __init__(self, mask_id: int, seed: int, per_sample_limit: int = 10) -> None:
        self.mask_id = int(mask_id)
        self.rng = random.Random(seed)
        self.per_sample_limit = int(per_sample_limit)
        self._pending: list[dict[str, Any]] = []

    def begin_sample(self) -> None:
        self._pending = []

    def on_step(self, state, _predictions, _commits) -> None:
        selected = self.rng.random() < 0.25
        if not selected or len(self._pending) >= self.per_sample_limit:
            return
        gaps = find_gaps(state.x, state.bs, state.be, self.mask_id)
        if not gaps:
            return
        gap = gaps[0]
        if gap.r - gap.l + 1 < 3:
            return
        self._pending.append(
            {
                "x": state.x.copy().tolist(),
                "bs": int(state.bs),
                "be": int(state.be),
                "gap": [gap.l, gap.r, gap.left_anchor, gap.right_anchor],
                "step_in_block": int(state.step_in_block),
            }
        )

    def finish_sample(self, sample_id: str, final: list[int]) -> list[dict[str, Any]]:
        snapshots = []
        for index, snapshot in enumerate(self._pending):
            snapshots.append(
                {
                    "sample_id": sample_id,
                    "snapshot_index": index,
                    **snapshot,
                    "final": list(final),
                }
            )
        self._pending = []
        return snapshots


def _m3_config(config: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(config)
    result["decode"].update(
        {"base_rule": "threshold", "tau_base": 0.9, "cache": "none"}
    )
    result["eval"].update({"dataset": "gsm8k", "split": "dev", "limit": 50})
    result["drafter"] = {
        "enabled": False,
        "layout": "ours",
        "template": "t16",
        "tau_spec": 0.9,
        "depth1_rule": "tau_spec",
        "gap_policy": "no_touch",
        "use_left_tree": True,
        "max_extra_tokens": 96,
        "max_trees": 8,
        "table_k": 8,
        "marg_k": 8,
        "cand_source": "mix",
        "w_table": 1.0,
        "w_marg": 1.0,
        "reset_tables_per_sample": False,
    }
    return result


def _dist(logits: torch.Tensor, mask_id: int) -> torch.Tensor:
    scores = logits.float().clone()
    scores[..., mask_id] = -torch.inf
    return F.log_softmax(scores, dim=-1)


def _exact_batch(
    model: Any,
    snapshot: dict[str, Any],
    positions: list[int],
    tokens: list[int],
    mask_id: int,
    device: torch.device,
) -> tuple[np.ndarray, list[np.ndarray]]:
    sequences: list[np.ndarray] = []
    for prefix_length in range(len(positions)):
        values = np.asarray(snapshot["x"], dtype=np.int64).copy()
        values[positions[:prefix_length]] = tokens[:prefix_length]
        sequences.append(values)
    input_ids = torch.as_tensor(np.stack(sequences), dtype=torch.long, device=device)
    position_ids = torch.arange(input_ids.shape[1], dtype=torch.long, device=device)
    position_ids = position_ids.unsqueeze(0).expand(input_ids.shape[0], -1)
    rows = torch.as_tensor(positions, dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model(
            input_ids=input_ids,
            position_ids=position_ids,
            use_cache=False,
            logits_rows=rows,
        )
        logits = output.logits
        if logits.ndim == 2:
            logits = logits.unsqueeze(0)
        batch_rows = torch.arange(len(positions), dtype=torch.long, device=device)
        selected = logits[batch_rows, batch_rows]
        distributions = _dist(selected, mask_id).detach().cpu().numpy()
    return distributions, sequences


def _exact_single(
    model: Any,
    sequence: np.ndarray,
    position: int,
    mask_id: int,
    device: torch.device,
) -> np.ndarray:
    input_ids = torch.as_tensor(sequence, dtype=torch.long, device=device).unsqueeze(0)
    position_ids = torch.arange(input_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
    row = torch.as_tensor([position], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model(
            input_ids=input_ids,
            position_ids=position_ids,
            use_cache=False,
            logits_rows=row,
        )
        return _dist(output.logits, mask_id)[0].detach().cpu().numpy()


def _layout_dists(
    model: Any,
    snapshot: dict[str, Any],
    gap: Gap,
    tokens: list[int],
    layout_kind: str,
    mask_id: int,
    device: torch.device,
) -> tuple[list[np.ndarray], bool]:
    values = np.asarray(snapshot["x"], dtype=np.int64).copy()
    state = DecodeState(
        x=values,
        x_gpu=torch.as_tensor(values, dtype=torch.long, device=device).unsqueeze(0),
        prompt_len=int(snapshot["bs"]),
        N=len(values),
        bs=int(snapshot["bs"]),
        be=int(snapshot["be"]),
    )
    anchor_position = gap.l - 1
    tree = make_chain_tree(
        gap,
        1,
        anchor_position,
        int(values[anchor_position]),
        tokens,
    )
    plan = DraftPlan([gap], [tree])
    layout = build_layout(
        state,
        plan,
        {
            "decode": {"cache": "none"},
            "model": {"mask_id": mask_id},
            "debug": {"check_invariants": layout_kind == "ours"},
        },
        layout=layout_kind,
    )
    simsd_i3_detected = False
    if layout_kind == "simsd_chain":
        try:
            check_invariants(layout)
        except AssertionError as error:
            if not str(error).startswith("I3"):
                raise
            simsd_i3_detected = True

    log_probs = _layout_log_probs(model, layout, mask_id)

    def get(row: int) -> np.ndarray:
        return log_probs[layout.logits_index[row]]

    if layout_kind == "ours":
        result = [get(layout.base_rows[gap.l])]
        result.extend(get(layout.q_rows[(tree.tid, node.idx)]) for node in tree.nodes)
    else:
        result = [
            get(layout.simsd_rows[(tree.tid, depth)])
            for depth in range(1, len(tree.nodes) + 2)
        ]
    return result, simsd_i3_detected


def _layout_log_probs(
    model: Any,
    layout: Layout,
    mask_id: int,
    input_ids: torch.Tensor | None = None,
) -> np.ndarray:
    with torch.inference_mode():
        output = model_forward(
            model,
            layout.input_ids if input_ids is None else input_ids,
            layout.position_ids,
            layout.attn_mask,
            layout.past_kv,
            use_cache=False,
            logits_rows=layout.logits_rows,
        )
        return _dist(output.logits, mask_id).detach().cpu().numpy()


def _alternate_token(token: int, vocab_size: int, mask_id: int) -> int:
    for offset in range(1, vocab_size + 1):
        candidate = (token + offset) % vocab_size
        if candidate != mask_id:
            return candidate
    raise ValueError("Vocabulary has no non-MASK alternative token")


def _paired_intervention_case(
    layout: Layout,
    model: Any,
    mask_id: int,
    baseline_runs: list[np.ndarray],
    readout_row: int,
    readout_kind: str,
    readout_tree: int | None,
    readout_node: int | None,
    readout_depth: int,
    changed_tree: int,
    changed_node: int,
) -> dict[str, Any]:
    fed_count = len(layout.fed_positions)
    slot = next(
        slot
        for slot, extra in enumerate(layout.extras)
        if extra.kind == "d"
        and extra.tid == changed_tree
        and extra.node_idx == changed_node
    )
    extra = layout.extras[slot]
    changed_input = layout.input_ids.clone()
    replacement = _alternate_token(
        int(extra.token),
        int(model.config.vocab_size),
        mask_id,
    )
    changed_input[0, fed_count + slot] = replacement
    intervened = _layout_log_probs(model, layout, mask_id, changed_input)

    def compare(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
        p_first = np.exp(first.astype(np.float64))
        p_second = np.exp(second.astype(np.float64))
        return {
            "max_abs_probability_delta": float(np.max(np.abs(p_first - p_second))),
            "kl_baseline_to_candidate": _kl(first, second),
            "top1_changed": bool(np.argmax(first) != np.argmax(second)),
        }

    index = layout.logits_index[readout_row]
    noise = [compare(baseline_runs[0][index], run[index]) for run in baseline_runs[1:]]
    intervention = compare(baseline_runs[0][index], intervened[index])
    return {
        "readout_kind": readout_kind,
        "readout_tree": readout_tree,
        "readout_node": readout_node,
        "readout_depth": readout_depth,
        "changed_tree": changed_tree,
        "changed_node": changed_node,
        "original_token": extra.token,
        "replacement_token": replacement,
        "intervention": intervention,
        "numeric_noise_baseline": {
            "replicate_pairs": len(noise),
            "max_abs_probability_delta": max(
                item["max_abs_probability_delta"] for item in noise
            ),
            "max_kl_baseline_to_candidate": max(
                item["kl_baseline_to_candidate"] for item in noise
            ),
            "top1_changed_count": sum(item["top1_changed"] for item in noise),
        },
    }


def _run_paired_interventions(
    model: Any,
    snapshot: dict[str, Any],
    mask_id: int,
    device: torch.device,
) -> dict[str, Any]:
    left, right, left_anchor = map(int, snapshot["gap"][:3])
    right_anchor = snapshot["gap"][3]
    if right_anchor is None or right - left + 1 < 4:
        raise ValueError("Paired intervention requires a bidirectional gap of length >= 4")
    right_anchor = int(right_anchor)
    gap = Gap(left, right, left_anchor, right_anchor)
    values = np.asarray(snapshot["x"], dtype=np.int64)
    reference = [int(token) for token in snapshot["final"]]
    vocab_size = int(model.config.vocab_size)
    p0, p1, p2 = left, left + 1, left + 2
    alternate_root = _alternate_token(reference[p0], vocab_size, mask_id)
    alternate_deep = _alternate_token(reference[p2], vocab_size, mask_id)
    nodes = [
        TreeNode(0, -1, 1, p0, reference[p0], p1, [0]),
        TreeNode(1, -1, 1, p0, alternate_root, p1, [1]),
        TreeNode(2, 0, 2, p1, reference[p1], p2, [0, 2]),
        TreeNode(3, 2, 3, p2, reference[p2], p2 + 1, [0, 2, 3]),
        TreeNode(4, 2, 3, p2, alternate_deep, p2 + 1, [0, 2, 4]),
    ]
    nodes[0].children[reference[p1]] = 2
    nodes[2].children[reference[p2]] = 3
    nodes[2].children[alternate_deep] = 4
    right_tree = DraftTree(
        0,
        gap,
        1,
        left_anchor,
        int(values[left_anchor]),
        p0,
        nodes,
        {reference[p0]: 0, alternate_root: 1},
    )
    left_tree_node = TreeNode(
        0, -1, 1, right, reference[right], right - 1, [0]
    )
    left_tree = DraftTree(
        1,
        gap,
        -1,
        right_anchor,
        int(values[right_anchor]),
        right,
        [left_tree_node],
        {reference[right]: 0},
    )
    state = DecodeState(
        x=values.copy(),
        x_gpu=torch.as_tensor(values, dtype=torch.long, device=device).unsqueeze(0),
        prompt_len=int(snapshot["bs"]),
        N=len(values),
        bs=int(snapshot["bs"]),
        be=int(snapshot["be"]),
    )
    layout = build_layout(
        state,
        DraftPlan([gap], [right_tree, left_tree]),
        {
            "decode": {"cache": "none"},
            "model": {"mask_id": mask_id},
            "debug": {"check_invariants": True},
        },
        layout="ours",
    )
    baseline_runs = [
        _layout_log_probs(model, layout, mask_id)
        for _ in range(3)
    ]
    cases = (
        # Check the base distribution at the first gap position directly.
        ("current_depth1", layout.base_rows[left], "base", None, None, 1, 0, 0),
        ("sibling_depth1", layout.q_rows[(0, 0)], "q", 0, 0, 1, 0, 1),
        ("current_depth2", layout.q_rows[(0, 2)], "q", 0, 2, 2, 0, 3),
        ("sibling_depth3", layout.q_rows[(0, 3)], "q", 0, 3, 3, 0, 4),
        ("opposite_direction_tree", layout.q_rows[(0, 3)], "q", 0, 3, 3, 1, 0),
        # Check the left-tree readout against a perturbation in the right tree.
        (
            "left_tree_q_isolated_from_right_tree",
            layout.q_rows[(1, 0)],
            "q",
            1,
            0,
            1,
            0,
            0,
        ),
    )
    results = {
        name: _paired_intervention_case(
            layout,
            model,
            mask_id,
            baseline_runs,
            readout_row,
            readout_kind,
            readout_tree,
            readout_node,
            readout_depth,
            changed_tree,
            changed_node,
        )
        for (
            name,
            readout_row,
            readout_kind,
            readout_tree,
            readout_node,
            readout_depth,
            changed_tree,
            changed_node,
        ) in cases
    }
    return {
        "sample_id": snapshot["sample_id"],
        "snapshot_index": snapshot["snapshot_index"],
        "gap": [left, right],
        "dtype": str(next(model.parameters()).dtype),
        "sequence_length": len(values),
        "query_rows": len(layout.fed_positions) + len(layout.extras),
        "extra_rows": len(layout.extras),
        "cases": results,
    }


def _kl(reference: np.ndarray, candidate: np.ndarray) -> float:
    finite = np.isfinite(reference)
    probabilities = np.zeros_like(reference, dtype=np.float64)
    probabilities[finite] = np.exp(reference[finite].astype(np.float64))
    terms = np.zeros_like(probabilities)
    terms[finite] = probabilities[finite] * (
        reference[finite].astype(np.float64) - candidate[finite].astype(np.float64)
    )
    return float(terms.sum())


def _decision(log_probs: np.ndarray, threshold: float) -> int | None:
    best = int(np.argmax(log_probs))
    return best if float(np.exp(log_probs[best])) >= threshold else None


def _new_metric_bucket() -> dict[str, Any]:
    return {
        "count": 0,
        "kl_sum": 0.0,
        "top1_matches": 0,
        "delta_logp_sum": 0.0,
        "replacement_delta_count": 0,
        "replacement_delta_logp_sum": 0.0,
        "decision_matches": {str(tau): 0 for tau in _DECISION_THRESHOLDS},
    }


def _record_distribution(
    bucket: dict[str, Any],
    exact: np.ndarray,
    approximate: np.ndarray,
    reference_token: int,
    replacement_token: int | None = None,
) -> tuple[float, float | None]:
    delta = float(approximate[reference_token] - exact[reference_token])
    replacement_delta = None
    if replacement_token is not None:
        replacement_delta = float(
            approximate[replacement_token] - exact[replacement_token]
        )
        bucket["replacement_delta_count"] += 1
        bucket["replacement_delta_logp_sum"] += replacement_delta
    bucket["count"] += 1
    bucket["kl_sum"] += _kl(exact, approximate)
    bucket["top1_matches"] += int(np.argmax(exact) == np.argmax(approximate))
    bucket["delta_logp_sum"] += delta
    for tau in _DECISION_THRESHOLDS:
        bucket["decision_matches"][str(tau)] += int(
            _decision(exact, tau) == _decision(approximate, tau)
        )
    return delta, replacement_delta


def _finish_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    count = bucket["count"]
    return {
        "count": count,
        "mean_kl_exact_to_layout": bucket["kl_sum"] / count if count else None,
        "top1_agreement": bucket["top1_matches"] / count if count else None,
        "mean_delta_logp_reference": bucket["delta_logp_sum"] / count if count else None,
        "replacement_token_count": bucket["replacement_delta_count"],
        "mean_delta_logp_replacement": (
            bucket["replacement_delta_logp_sum"] / bucket["replacement_delta_count"]
            if bucket["replacement_delta_count"]
            else None
        ),
        "decision_agreement": {
            tau: matches / count if count else None
            for tau, matches in bucket["decision_matches"].items()
        },
    }


def _second_token(log_probs: np.ndarray) -> int:
    top = np.argpartition(log_probs, -2)[-2:]
    return int(top[np.argmin(log_probs[top])])


def _analyze_snapshot(
    model: Any,
    snapshot: dict[str, Any],
    mask_id: int,
    device: torch.device,
    perturb_rng: random.Random,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    left, right, left_anchor = map(int, snapshot["gap"][:3])
    right_anchor = snapshot["gap"][3]
    gap = Gap(left, right, left_anchor, None if right_anchor is None else int(right_anchor))
    length = right - left + 1
    draft_count = min(4, length - 1)
    positions = [left + index for index in range(draft_count + 1)]
    reference_tokens = [int(snapshot["final"][position]) for position in positions]
    exact_correct, correct_sequences = _exact_batch(
        model, snapshot, positions, reference_tokens, mask_id, device
    )
    perturb_depth = perturb_rng.randrange(draft_count)
    perturbed_tokens = list(reference_tokens)
    perturbed_tokens[perturb_depth] = _second_token(exact_correct[perturb_depth])
    replacement_matches_reference = (
        perturbed_tokens[perturb_depth] == reference_tokens[perturb_depth]
    )

    results: dict[str, Any] = {
        "sample_id": snapshot["sample_id"],
        "snapshot_index": snapshot["snapshot_index"],
        "gap": [left, right],
        "positions": positions,
        "draft_count": draft_count,
        "perturbed_index": perturb_depth,
        "perturbed_depth": perturb_depth + 1,
        "perturbation": {
            "reference_token": reference_tokens[perturb_depth],
            "replacement_token": perturbed_tokens[perturb_depth],
            "same_as_reference": replacement_matches_reference,
            "actually_changed": not replacement_matches_reference,
            "methods": {},
        },
        "simsd_i3_detected": False,
    }
    exact_conditions: dict[str, np.ndarray] = {"correct": exact_correct}
    for condition, tokens in (
        ("correct", reference_tokens),
        ("perturbed", perturbed_tokens),
    ):
        if condition == "perturbed":
            exact_conditions[condition], _ = _exact_batch(
                model, snapshot, positions, tokens, mask_id, device
            )
        exact = exact_conditions[condition]
        ours, _ = _layout_dists(
            model, snapshot, gap, tokens[:draft_count], "ours", mask_id, device
        )
        simsd, simsd_i3_detected = _layout_dists(
            model, snapshot, gap, tokens[:draft_count], "simsd_chain", mask_id, device
        )
        results["simsd_i3_detected"] |= simsd_i3_detected
        for method, approximate in (("ours", ours), ("simsd_chain", simsd)):
            depth_results = []
            for depth, (reference, estimate) in enumerate(zip(exact, approximate), start=1):
                bucket = metrics["by_method"][method][condition][depth]
                replacement_token = (
                    perturbed_tokens[perturb_depth]
                    if condition == "perturbed" and depth == perturb_depth + 1
                    else None
                )
                delta, replacement_delta = _record_distribution(
                    bucket,
                    reference,
                    estimate,
                    reference_tokens[depth - 1],
                    replacement_token,
                )
                depth_results.append(
                    {
                        "depth": depth,
                        "kl_exact_to_layout": _kl(reference, estimate),
                        "top1_match": bool(np.argmax(reference) == np.argmax(estimate)),
                        "delta_logp_reference": delta,
                        "delta_logp_replacement": replacement_delta,
                        "decision_agreement": {
                            str(tau): (
                                _decision(reference, tau) == _decision(estimate, tau)
                            )
                            for tau in _DECISION_THRESHOLDS
                        },
                    }
                )
                if condition == "perturbed" and depth == perturb_depth + 1:
                    proposal_token = perturbed_tokens[perturb_depth]
                    proposal_delta = replacement_delta
                    if proposal_delta is None:
                        raise AssertionError("Perturbed depth is missing its replacement token")
                    perturbed_bucket = metrics["perturbed_effects"][method]
                    perturbed_bucket["count"] += 1
                    perturbed_bucket["inflation_sum"] += proposal_delta
                    perturbed_bucket["same_as_reference_count"] += int(
                        replacement_matches_reference
                    )
                    false_accepts = {}
                    for tau in _DECISION_THRESHOLDS:
                        exact_decision = _decision(reference, tau)
                        layout_decision = _decision(estimate, tau)
                        false_accept = int(
                            layout_decision == tokens[perturb_depth]
                            and exact_decision != tokens[perturb_depth]
                        )
                        false_accepts[str(tau)] = bool(false_accept)
                        perturbed_bucket["false_accept"][str(tau)] += false_accept
                        if not replacement_matches_reference:
                            perturbed_bucket["changed_false_accept"][str(tau)] += (
                                false_accept
                            )
                    if not replacement_matches_reference:
                        perturbed_bucket["changed_count"] += 1
                        perturbed_bucket["changed_inflation_sum"] += proposal_delta
                    results["perturbation"]["methods"][method] = {
                        "logp_inflation": proposal_delta,
                        "false_accept": false_accepts,
                    }
            results.setdefault(condition, {})[method] = depth_results

    noise_by_depth = []
    for depth, (sequence, position, exact) in enumerate(
        zip(correct_sequences, positions, exact_correct), start=1
    ):
        single = _exact_single(model, sequence, position, mask_id, device)
        metrics["noise_floor"][depth]["count"] += 1
        metrics["noise_floor"][depth]["kl_sum"] += _kl(single, exact)
        metrics["noise_floor"][depth]["top1_mismatch"] += int(
            np.argmax(single) != np.argmax(exact)
        )
        noise_by_depth.append(_kl(single, exact))
    results["noise_floor_kl_single_to_batch"] = noise_by_depth
    return results


def _serialize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "by_method": {
            method: {
                condition: {
                    str(depth): _finish_bucket(bucket)
                    for depth, bucket in sorted(depths.items())
                }
                for condition, depths in conditions.items()
            }
            for method, conditions in metrics["by_method"].items()
        },
        "perturbed_effects": {
            method: {
                "count": values["count"],
                "mean_logp_inflation_at_perturbed_depth": (
                    values["inflation_sum"] / values["count"] if values["count"] else None
                ),
                "false_accept_rate": {
                    tau: count / values["count"] if values["count"] else None
                    for tau, count in values["false_accept"].items()
                },
                "replacement_token_same_as_reference_count": values[
                    "same_as_reference_count"
                ],
                "replacement_token_changed_count": values["changed_count"],
                "replacement_token_same_as_reference_rate": (
                    values["same_as_reference_count"] / values["count"]
                    if values["count"]
                    else None
                ),
                "actually_changed_subset": {
                    "count": values["changed_count"],
                    "mean_logp_inflation_at_perturbed_depth": (
                        values["changed_inflation_sum"] / values["changed_count"]
                        if values["changed_count"]
                        else None
                    ),
                    "false_accept_rate": {
                        tau: count / values["changed_count"]
                        if values["changed_count"]
                        else None
                        for tau, count in values["changed_false_accept"].items()
                    },
                },
            }
            for method, values in metrics["perturbed_effects"].items()
        },
        "noise_floor": {
            str(depth): {
                "count": values["count"],
                "mean_kl_single_to_batch": (
                    values["kl_sum"] / values["count"] if values["count"] else None
                ),
                "top1_mismatch_rate": (
                    values["top1_mismatch"] / values["count"] if values["count"] else None
                ),
            }
            for depth, values in sorted(metrics["noise_floor"].items())
        },
    }


def _make_metrics() -> dict[str, Any]:
    return {
        "by_method": {
            method: {
                condition: defaultdict(_new_metric_bucket)
                for condition in ("correct", "perturbed")
            }
            for method in ("ours", "simsd_chain")
        },
        "perturbed_effects": {
            method: {
                "count": 0,
                "inflation_sum": 0.0,
                "same_as_reference_count": 0,
                "changed_count": 0,
                "changed_inflation_sum": 0.0,
                "false_accept": {str(tau): 0 for tau in _DECISION_THRESHOLDS},
                "changed_false_accept": {
                    str(tau): 0 for tau in _DECISION_THRESHOLDS
                },
            }
            for method in ("ours", "simsd_chain")
        },
        "noise_floor": defaultdict(
            lambda: {"count": 0, "kl_sum": 0.0, "top1_mismatch": 0}
        ),
    }


def _sample_bootstrap_summary(
    values_by_sample: dict[str, list[float]],
    rng: np.random.Generator,
    replicates: int,
) -> dict[str, Any]:
    sample_means = np.asarray(
        [
            float(np.mean(values_by_sample[sample_id]))
            for sample_id in sorted(values_by_sample)
        ],
        dtype=np.float64,
    )
    if not len(sample_means):
        return {
            "sample_count": 0,
            "snapshot_observations": 0,
            "sample_weighted_mean": None,
            "bootstrap_95ci": [None, None],
        }
    indices = rng.integers(
        0,
        len(sample_means),
        size=(replicates, len(sample_means)),
    )
    estimates = sample_means[indices].mean(axis=1)
    return {
        "sample_count": len(sample_means),
        "snapshot_observations": sum(len(values) for values in values_by_sample.values()),
        "sample_weighted_mean": float(sample_means.mean()),
        "bootstrap_95ci": [
            float(np.quantile(estimates, 0.025)),
            float(np.quantile(estimates, 0.975)),
        ],
    }


def _sample_level_bootstrap(
    snapshot_results: list[dict[str, Any]],
    seed: int,
    replicates: int = 1000,
) -> dict[str, Any]:
    metric_values: dict[tuple[str, str, str, str], dict[str, list[float]]] = {}
    perturb_values: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    replacement_matches: dict[str, list[float]] = {}

    def add(
        buckets: dict[Any, dict[str, list[float]]],
        key: Any,
        sample_id: str,
        value: float,
    ) -> None:
        buckets.setdefault(key, {}).setdefault(sample_id, []).append(float(value))

    for result in snapshot_results:
        sample_id = str(result["sample_id"])
        for condition in ("correct", "perturbed"):
            for method in ("ours", "simsd_chain"):
                for item in result[condition][method]:
                    depth = str(item["depth"])
                    for metric, value in (
                        ("mean_kl_exact_to_layout", item["kl_exact_to_layout"]),
                        ("top1_agreement", item["top1_match"]),
                        ("mean_delta_logp_reference", item["delta_logp_reference"]),
                        ("mean_delta_logp_replacement", item["delta_logp_replacement"]),
                    ):
                        if value is not None:
                            add(metric_values, (method, condition, depth, metric), sample_id, value)
                    for tau, value in item["decision_agreement"].items():
                        add(
                            metric_values,
                            (method, condition, depth, f"decision_agreement_{tau}"),
                            sample_id,
                            value,
                        )

        perturbation = result["perturbation"]
        same_reference = bool(perturbation["same_as_reference"])
        replacement_matches.setdefault(sample_id, []).append(float(same_reference))
        for method, effect in perturbation["methods"].items():
            for subset in ("all", "actually_changed"):
                if subset == "actually_changed" and not perturbation["actually_changed"]:
                    continue
                add(
                    perturb_values,
                    (subset, method, "mean_logp_inflation"),
                    sample_id,
                    effect["logp_inflation"],
                )
                for tau, value in effect["false_accept"].items():
                    add(
                        perturb_values,
                        (subset, method, f"false_accept_rate_{tau}"),
                        sample_id,
                        value,
                    )

    rng = np.random.default_rng(seed)
    by_method: dict[str, Any] = {}
    for (method, condition, depth, metric), values in sorted(metric_values.items()):
        by_method.setdefault(method, {}).setdefault(condition, {}).setdefault(depth, {})[
            metric
        ] = _sample_bootstrap_summary(values, rng, replicates)

    perturbed_effects: dict[str, Any] = {}
    for (subset, method, metric), values in sorted(perturb_values.items()):
        perturbed_effects.setdefault(subset, {}).setdefault(method, {})[metric] = (
            _sample_bootstrap_summary(values, rng, replicates)
        )
    return {
        "unit": "sample_id; snapshots are averaged within each sample before resampling",
        "bootstrap_replicates": replicates,
        "by_method": by_method,
        "perturbed_effects": perturbed_effects,
        "replacement_token_same_as_reference_rate": _sample_bootstrap_summary(
            replacement_matches, rng, replicates
        ),
    }


def _config_fingerprint(config: dict[str, Any]) -> str:
    canonical = yaml.safe_dump(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _load_baseline_cache(
    run_dir: Path,
    config: dict[str, Any],
    examples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    metadata_path = run_dir / "snapshots.meta.json"
    sample_path = run_dir / "samples.jsonl"
    snapshot_path = run_dir / "snapshots.jsonl"
    if not metadata_path.exists():
        config_path = run_dir / "config.yaml"
        log_path = run_dir / "run.log"
        if (
            not sample_path.is_file()
            or not snapshot_path.is_file()
            or not config_path.is_file()
            or not log_path.is_file()
        ):
            return None
        existing_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if existing_config != config:
            raise RuntimeError("M3 output directory already contains a different config")
        if "Baseline pass complete; analyzing" not in log_path.read_text(encoding="utf-8"):
            return None
        metadata = None
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("config_sha256") != _config_fingerprint(config):
            raise RuntimeError("Cached M3 snapshots were produced with a different config")

    if not sample_path.is_file() or not snapshot_path.is_file():
        raise RuntimeError("Incomplete M3 baseline cache; remove its metadata to rerun")
    samples = [
        json.loads(line)
        for line in sample_path.read_text(encoding="utf-8").splitlines()
    ]
    snapshots = [
        json.loads(line)
        for line in snapshot_path.read_text(encoding="utf-8").splitlines()
    ]
    expected_ids = [str(example["id"]) for example in examples]
    if [str(sample["id"]) for sample in samples] != expected_ids:
        raise RuntimeError("M3 sample cache has unexpected ids or ordering")
    if metadata is not None and metadata.get("sample_count") != len(samples):
        raise RuntimeError("M3 sample cache count does not match its metadata")
    if metadata is not None and metadata.get("snapshot_count") != len(snapshots):
        raise RuntimeError("M3 snapshot cache count does not match its metadata")
    for snapshot in snapshots:
        if str(snapshot.get("sample_id")) not in set(expected_ids):
            raise RuntimeError("M3 snapshot cache contains an unknown sample id")
        if len(snapshot.get("x", [])) != len(snapshot.get("final", [])):
            raise RuntimeError("M3 snapshot input and final token lengths differ")
    if metadata is None:
        metadata_path.write_text(
            json.dumps(
                {
                    "config_sha256": _config_fingerprint(config),
                    "sample_count": len(samples),
                    "snapshot_count": len(snapshots),
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return samples, snapshots


def run_fidelity(config: dict[str, Any], root: Path) -> Path:
    config = _m3_config(config)
    seed = int(config["eval"]["seed"])
    seed_everything(seed)
    examples = load_examples("gsm8k", "dev", 50)
    if len(examples) != 50:
        raise RuntimeError(f"M3 requires 50 GSM8K dev examples, found {len(examples)}")

    run_dir = (
        root
        / config["eval"]["out_dir"]
        / f"{datetime.now():%Y%m%d}_gsm8k_fidelity_none_m3"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    if config_path.is_file():
        existing_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        has_cached_files = any(
            (run_dir / name).exists()
            for name in ("samples.jsonl", "snapshots.jsonl", "snapshots.meta.json")
        )
        if existing_config != config and has_cached_files:
            raise RuntimeError("M3 output directory already contains a different config")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(_git_state(root), encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(run_dir / "run.log"),
            logging.StreamHandler(),
        ],
        force=True,
    )

    model, tokenizer, special_ids, eos_id = _load_model(config)
    collector = SnapshotCollector(int(config["model"]["mask_id"]), seed)
    cached = _load_baseline_cache(run_dir, config, examples)
    samples, snapshots = cached if cached is not None else ([], [])
    snapshots_path = run_dir / "snapshots.jsonl"
    samples_path = run_dir / "samples.jsonl"
    if cached is None:
        with snapshots_path.open("w", encoding="utf-8") as snapshot_file, samples_path.open(
            "w", encoding="utf-8"
        ) as sample_file:
            warmup_count = min(int(config["eval"]["warmup"]), len(examples))
            for example in examples[:warmup_count]:
                generate(
                    model,
                    _prompt_ids(tokenizer, example, "gsm8k"),
                    config,
                    tokenizer,
                    special_ids,
                    eos_id,
                )
            LOGGER.info("Warmup complete for %d samples", warmup_count)

            for index, example in enumerate(examples):
                collector.begin_sample()
                prompt_ids = _prompt_ids(tokenizer, example, "gsm8k")
                output_text, decode_metrics, generated = generate(
                    model,
                    prompt_ids,
                    config,
                    tokenizer,
                    special_ids,
                    eos_id,
                    step_hook=collector.on_step,
                    return_token_ids=True,
                )
                final = prompt_ids + generated
                sample_snapshots = collector.finish_sample(str(example["id"]), final)
                snapshots.extend(sample_snapshots)
                for snapshot in sample_snapshots:
                    snapshot_file.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
                correct = _score("gsm8k", example, output_text)
                sample_file.write(
                    json.dumps(
                        {
                            "id": example["id"],
                            "output_text": output_text,
                            "correct": correct,
                            **decode_metrics,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                snapshot_file.flush()
                sample_file.flush()
                samples.append(
                    {
                        "id": example["id"],
                        "output_text": output_text,
                        "correct": correct,
                        **decode_metrics,
                    }
                )
                if (index + 1) % 10 == 0:
                    LOGGER.info(
                        "Baseline pass %d/50 complete; snapshots=%d",
                        index + 1,
                        len(snapshots),
                    )
        (run_dir / "snapshots.meta.json").write_text(
            json.dumps(
                {
                    "config_sha256": _config_fingerprint(config),
                    "sample_count": len(samples),
                    "snapshot_count": len(snapshots),
                }
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        LOGGER.info("Reusing cached baseline with %d snapshots", len(snapshots))

    LOGGER.info("Baseline pass complete; analyzing %d snapshots", len(snapshots))
    device = torch.device(config["model"]["device"])
    metrics = _make_metrics()
    perturb_rng = random.Random(seed + 1)
    snapshot_results_path = run_dir / "fidelity_events.jsonl"
    simsd_i3_count = 0
    snapshot_results: list[dict[str, Any]] = []
    with snapshot_results_path.open("w", encoding="utf-8") as result_file:
        for index, snapshot in enumerate(snapshots):
            result = _analyze_snapshot(
                model,
                snapshot,
                int(config["model"]["mask_id"]),
                device,
                perturb_rng,
                metrics,
            )
            simsd_i3_count += int(result["simsd_i3_detected"])
            snapshot_results.append(result)
            result_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            result_file.flush()
            if (index + 1) % 10 == 0 or index + 1 == len(snapshots):
                LOGGER.info("Fidelity analysis %d/%d complete", index + 1, len(snapshots))

    eligible_intervention_snapshots = [
        snapshot
        for snapshot in snapshots
        if snapshot["gap"][3] is not None
        and int(snapshot["gap"][1]) - int(snapshot["gap"][0]) + 1 >= 4
    ]
    if not eligible_intervention_snapshots:
        raise RuntimeError(
            "No cached snapshot supports a bidirectional length-4 paired intervention"
        )
    paired_interventions = _run_paired_interventions(
        model,
        eligible_intervention_snapshots[0],
        int(config["model"]["mask_id"]),
        device,
    )
    for case in paired_interventions["cases"].values():
        intervention = case["intervention"]
        noise = case["numeric_noise_baseline"]
        case["within_numeric_noise"] = (
            intervention["max_abs_probability_delta"]
            <= max(noise["max_abs_probability_delta"] * 10, 1e-7)
            and intervention["kl_baseline_to_candidate"]
            <= max(noise["max_kl_baseline_to_candidate"] * 10, 1e-10)
            and not intervention["top1_changed"]
        )
    fidelity = {
        "dataset": "gsm8k",
        "split": "dev",
        "samples": len(examples),
        "snapshot_count": len(snapshots),
        "sampling_probability": 0.25,
        "max_snapshots_per_sample": 10,
        "dtype": config["model"]["dtype"],
        "metrics": _serialize_metrics(metrics),
        "sample_level_bootstrap": _sample_level_bootstrap(
            snapshot_results,
            seed + 2,
        ),
        "paired_interventions_bf16": paired_interventions,
        "simsd_i3_detected_snapshots": simsd_i3_count,
    }
    (run_dir / "fidelity.json").write_text(
        json.dumps(fidelity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = summarize_samples(samples, "gsm8k", "fastdllm_fidelity")
    summary["cache"] = "none"
    summary["snapshot_count"] = len(snapshots)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    LOGGER.info("M3 fidelity results saved to %s", run_dir)
    return run_dir
