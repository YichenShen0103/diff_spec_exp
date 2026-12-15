from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from dlmsd.adapter import KVCache
from dlmsd.decoding.engine import DecodeState
from dlmsd.spec.tree import DraftPlan, DraftTree, TreeNode


@dataclass(frozen=True)
class ExtraToken:
    kind: str
    tid: int
    node_idx: int | None
    position: int
    token: int | None
    depth: int


@dataclass
class Layout:
    input_ids: torch.LongTensor
    position_ids: torch.LongTensor
    attn_mask: torch.BoolTensor | None
    past_kv: KVCache | None
    logits_rows: torch.LongTensor
    logits_index: dict[int, int]
    base_rows: dict[int, int]
    q_rows: dict[tuple[int, int], int]
    simsd_rows: dict[tuple[int, int], int]
    tree_nodes: dict[int, list[TreeNode]]
    cache_rows: list[int] | None
    cache_positions: list[int] | None
    fed_positions: list[int]
    extras: list[ExtraToken]
    layout: str
    past_positions: torch.LongTensor
    mask_id: int
    bs: int
    be: int


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name, {})
    return value if isinstance(value, dict) else {}


def _cache_mode(config: dict[str, Any]) -> str:
    mode = _section(config, "decode").get("cache", config.get("cache", "none"))
    if mode not in {"none", "prefix", "dual"}:
        raise ValueError(f"Unknown cache mode {mode!r}")
    return mode


def _layout_kind(config: dict[str, Any], override: str | None) -> str:
    kind = override or _section(config, "drafter").get(
        "layout", config.get("layout", "ours")
    )
    if kind not in {"ours", "simsd_chain"}:
        raise ValueError(f"Unknown draft layout {kind!r}")
    return kind


def _chain_extras(
    tree: DraftTree,
    slot_offset: int,
) -> tuple[list[ExtraToken], list[int], list[int], list[int]]:
    nodes = tree.chain()
    if not nodes:
        return [], [], [], []

    positions = [node.pos for node in nodes] + [nodes[-1].target]
    if any(
        positions[index + 1] != positions[index] + tree.dir
        for index in range(len(positions) - 1)
    ):
        raise ValueError("SimSD chain nodes must occupy consecutive positions")

    extras: list[ExtraToken] = []
    d_slots: list[int] = []
    q_slots: list[int] = []
    for node in nodes:
        node.d_slot = slot_offset + len(extras)
        d_slots.append(node.d_slot)
        extras.append(
            ExtraToken("simsd_d", tree.tid, node.idx, node.pos, node.tok, node.depth)
        )
        node.q_slot = slot_offset + len(extras)
        q_slots.append(node.q_slot)
        extras.append(
            ExtraToken("simsd_q", tree.tid, node.idx, node.pos, None, node.depth)
        )
    terminal_depth = len(nodes) + 1
    terminal_slot = slot_offset + len(extras)
    extras.append(
        ExtraToken(
            "simsd_q",
            tree.tid,
            None,
            positions[-1],
            None,
            terminal_depth,
        )
    )
    q_slots.append(terminal_slot)
    return extras, d_slots, q_slots, positions


def build_layout(
    state: DecodeState,
    plan: DraftPlan,
    config: dict[str, Any],
    layout: str | None = None,
) -> Layout:
    fast = (
        config.get("perf", {}).get("fast_layout", False)
        and _layout_kind(config, layout) == "ours"
        and _cache_mode(config) == "dual"
        and state.step_in_block > 0
        and any(tree.nodes for tree in plan.trees)
        and state.kv is not None
        and len(state.kv) + state.be - state.bs == state.N
        and state.kv.positions.tolist()
        == (list(range(state.bs)) + list(range(state.be, state.N)))
    )
    if not fast:
        return build_layout_reference(state, plan, config, layout)
    return _build_layout(state, plan, config, layout, fast=True)


def build_layout_reference(state, plan, config, layout=None):
    return _build_layout(state, plan, config, layout, fast=False)


def _dual_mask(plan, bs, block, cached, count):
    offset = cached + block
    mask = np.empty((block + count, offset + count), dtype=np.bool_)
    mask[:, :offset] = True
    mask[:, offset:] = False
    for tree in plan.trees:
        for node in tree.nodes:
            row = block + node.d_slot
            assert node.q_slot == node.d_slot + 1
            # Use actual path columns, including for non-contiguous custom paths.
            for index in node.path:
                ancestor = tree.nodes[index]
                mask[row : row + 2, cached + ancestor.pos - bs] = False
                mask[row : row + 2, offset + ancestor.d_slot] = True
            mask[row + 1, cached + node.target - bs] = False
            mask[row + 1, offset + node.q_slot] = True
    if not mask.any(axis=1).all():
        raise AssertionError("Attention rows must not be all False")
    return torch.from_numpy(mask)[None, None]


def _build_layout(
    state: DecodeState,
    plan: DraftPlan,
    config: dict[str, Any],
    layout: str | None = None,
    *,
    fast: bool,
) -> Layout:
    """Build base and draft rows while preserving the explicit cache column order."""
    cache_mode = _cache_mode(config)
    layout_kind = _layout_kind(config, layout)
    mask_id = int(
        _section(config, "model").get("mask_id", config.get("mask_id", 126336))
    )
    device = state.x_gpu.device
    first = cache_mode == "none" or state.step_in_block == 0
    if first:
        fed = list(range(state.N))
    elif cache_mode == "prefix":
        fed = list(range(state.bs, state.N))
    else:
        fed = list(range(state.bs, state.be))
    past_kv = None if first else state.kv
    if not first and past_kv is None:
        raise RuntimeError("Cache state is missing after the first block forward")
    past_positions = (
        torch.empty(0, dtype=torch.long) if past_kv is None else past_kv.positions
    )
    cache_length = int(past_positions.numel())
    if past_kv is not None and any(
        key.shape[-2] != cache_length or value.shape[-2] != cache_length
        for key, value in past_kv.layers
    ):
        raise AssertionError("Cache positions and key/value lengths differ")

    extras: list[ExtraToken] = []
    simsd_slots: dict[int, tuple[list[int], list[int], list[int]]] = {}
    tree_nodes = {tree.tid: tree.nodes for tree in plan.trees}
    for tree in plan.trees:
        if layout_kind == "ours":
            for node in tree.nodes:
                node.d_slot = len(extras)
                d = ExtraToken("d", tree.tid, node.idx, node.pos, node.tok, node.depth)
                extras.append(d)
                node.q_slot = len(extras)
                q = ExtraToken(
                    "q", tree.tid, node.idx, node.target, mask_id, node.depth
                )
                extras.append(q)
        else:
            current, d_slots, q_slots, chain_positions = _chain_extras(
                tree, len(extras)
            )
            extras.extend(current)
            simsd_slots[tree.tid] = (d_slots, q_slots, chain_positions)

    for extra in extras:
        if not state.bs <= extra.position < state.be:
            raise AssertionError("Draft extra position falls outside the current block")
        if extra.kind in {"d", "simsd_d"} and extra.token == mask_id:
            raise AssertionError("A draft content token cannot be MASK")

    fed_count = len(fed)
    query_count = fed_count + len(extras)
    key_count = cache_length + query_count
    base_rows = {position: row for row, position in enumerate(fed)}
    input_values = [int(state.x[position]) for position in fed]
    position_values = list(fed)
    input_values.extend(
        extra.token if extra.token is not None else mask_id for extra in extras
    )
    position_values.extend(extra.position for extra in extras)

    q_rows: dict[tuple[int, int], int] = {}
    simsd_rows: dict[tuple[int, int], int] = {}
    for slot, extra in enumerate(extras):
        row = fed_count + slot
        if extra.kind == "q":
            q_rows[(extra.tid, extra.node_idx)] = row
        elif extra.kind == "simsd_q":
            simsd_rows[(extra.tid, extra.depth)] = row

    unresolved_rows = [
        base_rows[position]
        for position in fed
        if state.bs <= position < state.be and int(state.x[position]) == mask_id
    ]
    readout_rows = list(unresolved_rows)
    readout_rows.extend(q_rows.values())
    readout_rows.extend(simsd_rows.values())
    logits_index = {row: index for index, row in enumerate(readout_rows)}

    attn_mask: torch.BoolTensor | None = None
    if fast:
        attn_mask = _dual_mask(plan, state.bs, fed_count, cache_length, len(extras)).to(
            device=device, non_blocking=True
        )
    elif extras:
        mask = torch.zeros((query_count, key_count), dtype=torch.bool)
        mask[:fed_count, : cache_length + fed_count] = True
        fed_columns = {position: cache_length + row for row, position in enumerate(fed)}

        for tree in plan.trees:
            tree_slots = [
                slot for slot, extra in enumerate(extras) if extra.tid == tree.tid
            ]
            if layout_kind == "ours":
                for node in tree.nodes:
                    path_positions = [tree.nodes[index].pos for index in node.path]
                    hidden = set(path_positions)
                    for kind, draft_row, draft_node in (
                        ("d", fed_count + node.d_slot, node),
                        ("q", fed_count + node.q_slot, node),
                    ):
                        mask[draft_row, : cache_length + fed_count] = True
                        for position in hidden:
                            if position not in fed_columns:
                                raise AssertionError(
                                    f"Draft position {position} is not a fed base column"
                                )
                            mask[draft_row, fed_columns[position]] = False
                        if kind == "q":
                            if node.target not in fed_columns:
                                raise AssertionError(
                                    f"Query target {node.target} is not a fed base column"
                                )
                            mask[draft_row, fed_columns[node.target]] = False
                        for ancestor_idx in node.path:
                            ancestor = tree.nodes[ancestor_idx]
                            mask[
                                draft_row, cache_length + fed_count + ancestor.d_slot
                            ] = True
                        if kind == "q":
                            mask[draft_row, cache_length + fed_count + node.q_slot] = (
                                True
                            )
            else:
                # This is the specification-derived LLaDA chain adaptation,
                # not a claim to reproduce the current upstream SimSD release.
                d_slots, q_slots, chain_positions = simsd_slots[tree.tid]
                for extra_slot in tree_slots:
                    row = fed_count + extra_slot
                    extra = extras[extra_slot]
                    mask[row, : cache_length + fed_count] = True
                    for position in chain_positions:
                        if position not in fed_columns:
                            raise AssertionError(
                                f"SimSD chain position {position} is not a fed base column"
                            )
                        mask[row, fed_columns[position]] = False
                    if extra.kind == "simsd_d":
                        index = extra.depth - 1
                        visible_d = d_slots[: index + 1]
                        visible_q = q_slots[index + 1 :]
                    else:
                        index = extra.depth - 1
                        visible_d = d_slots[:index]
                        visible_q = q_slots[index:]
                    for slot in visible_d + visible_q:
                        mask[row, cache_length + fed_count + slot] = True

        if not bool(mask.any(dim=-1).all()):
            raise AssertionError("Attention rows must not be all False")
        attn_mask = mask[None, None].to(device=device, non_blocking=True)

    cache_rows: list[int] | None = None
    cache_positions: list[int] | None = None
    if first and cache_mode != "none":
        keep = (
            (lambda position: position < state.bs)
            if cache_mode == "prefix"
            else (lambda position: position < state.bs or position >= state.be)
        )
        cache_rows = [row for row, position in enumerate(fed) if keep(position)]
        cache_positions = [fed[row] for row in cache_rows]

    result = Layout(
        input_ids=torch.as_tensor(
            input_values, dtype=torch.long, device=device
        ).unsqueeze(0),
        position_ids=torch.as_tensor(
            position_values, dtype=torch.long, device=device
        ).unsqueeze(0),
        attn_mask=attn_mask,
        past_kv=past_kv,
        logits_rows=torch.as_tensor(readout_rows, dtype=torch.long, device=device),
        logits_index=logits_index,
        base_rows=base_rows,
        q_rows=q_rows,
        simsd_rows=simsd_rows,
        tree_nodes=tree_nodes,
        cache_rows=cache_rows,
        cache_positions=cache_positions,
        fed_positions=fed,
        extras=extras,
        layout=layout_kind,
        past_positions=past_positions,
        mask_id=mask_id,
        bs=state.bs,
        be=state.be,
    )
    if bool(_section(config, "debug").get("check_invariants", False)):
        check_invariants(result)
    return result


def _visible_extra_slots(layout: Layout, row: int) -> list[int]:
    if layout.attn_mask is None:
        return []
    offset = len(layout.past_positions) + len(layout.fed_positions)
    return [
        column
        for column in torch.nonzero(layout.attn_mask[0, 0, row, offset:])
        .flatten()
        .tolist()
    ]


def _draft_closure(layout: Layout, start_row: int) -> set[int]:
    visited_rows: set[int] = set()
    draft_slots: set[int] = set()
    pending = [start_row]
    while pending:
        row = pending.pop()
        if row in visited_rows:
            continue
        visited_rows.add(row)
        for slot in _visible_extra_slots(layout, row):
            extra = layout.extras[slot]
            if extra.kind in {"d", "simsd_d"}:
                draft_slots.add(slot)
            pending.append(len(layout.fed_positions) + slot)
    return draft_slots


def check_invariants(layout: Layout) -> None:
    """Raise AssertionError on a violated layout invariant, including transitive leakage."""
    fed_count = len(layout.fed_positions)
    cache_length = len(layout.past_positions)
    query_count = fed_count + len(layout.extras)
    key_count = cache_length + query_count
    if layout.attn_mask is None:
        if layout.extras:
            raise AssertionError("I1: layouts with extras require an explicit mask")
        return
    mask = layout.attn_mask[0, 0].cpu()
    if tuple(mask.shape) != (query_count, key_count):
        raise AssertionError("Layout mask dimensions do not match its rows and columns")
    if not bool(mask.any(dim=-1).all()):
        raise AssertionError("Every attention row must see at least one key")
    if bool(mask[:fed_count, cache_length + fed_count :].any()):
        raise AssertionError("I1: base rows may not see extras")

    past_positions = layout.past_positions.detach().cpu().tolist()
    base_positions = past_positions + layout.fed_positions
    if len(set(base_positions)) != len(base_positions):
        raise AssertionError("Base and past cache positions must be unique")
    for slot, extra in enumerate(layout.extras):
        if not layout.bs <= extra.position < layout.be:
            raise AssertionError("Draft extra position falls outside the current block")
        row = fed_count + slot
        visible_positions = [
            position
            for column, position in enumerate(past_positions + layout.fed_positions)
            if bool(mask[row, column])
        ]
        visible_positions.extend(
            layout.extras[key].position for key in _visible_extra_slots(layout, row)
        )
        if Counter(visible_positions) != Counter(base_positions):
            raise AssertionError(
                f"I2: row {row} does not expose every absolute position exactly once"
            )

    expected_direct_d: dict[int, set[int]] = {}
    expected_readouts: list[tuple[int, set[int], int, str]] = []
    for tree_id, node_rows in layout.tree_nodes.items():
        if layout.layout == "ours":
            for node_idx, node in enumerate(node_rows):
                path_slots = {
                    next(
                        slot
                        for slot, extra in enumerate(layout.extras)
                        if extra.tid == tree_id
                        and extra.kind == "d"
                        and extra.node_idx == ancestor
                    )
                    for ancestor in node.path
                }
                expected_direct_d[fed_count + node.d_slot] = path_slots
                q_row = layout.q_rows[(tree_id, node_idx)]
                expected_readouts.append(
                    (q_row, path_slots, node.target, f"I3 q({tree_id},{node_idx})")
                )
        else:
            chain = node_rows
            for depth in range(1, len(chain) + 2):
                row = layout.simsd_rows[(tree_id, depth)]
                expected = {
                    slot
                    for slot, extra in enumerate(layout.extras)
                    if extra.tid == tree_id
                    and extra.kind == "simsd_d"
                    and extra.depth < depth
                }
                readout_position = (
                    chain[depth - 1].pos if depth <= len(chain) else chain[-1].target
                )
                expected_readouts.append(
                    (row, expected, readout_position, f"I3 simsd({tree_id},{depth})")
                )

    if layout.layout == "ours":
        for row, expected in expected_direct_d.items():
            actual = {
                slot
                for slot in _visible_extra_slots(layout, row)
                if layout.extras[slot].kind == "d"
            }
            if actual != expected:
                raise AssertionError(
                    f"I4: row {row} directly sees non-path draft tokens"
                )

    for row, expected_drafts, readout_position, label in expected_readouts:
        actual_drafts = _draft_closure(layout, row)
        if actual_drafts != expected_drafts:
            raise AssertionError(
                f"{label}: transitive draft visibility {sorted(actual_drafts)} "
                f"does not equal expected path {sorted(expected_drafts)}"
            )
        if any(
            layout.extras[slot].position == readout_position for slot in actual_drafts
        ):
            raise AssertionError(
                f"{label}: draft token at the readout position is visible"
            )

    expected_positions = [
        position for position in layout.fed_positions if position in layout.base_rows
    ] + [extra.position for extra in layout.extras]
    actual_positions = layout.position_ids[0].detach().cpu().tolist()
    if actual_positions != expected_positions:
        raise AssertionError("position_ids do not match the layout token positions")
