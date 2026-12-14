from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dlmsd.spec.candidates import RankingChanges, candidates
from dlmsd.spec.gaps import Gap
from dlmsd.spec.tables import NeighborTables, PrevMarginals


@dataclass
class TreeNode:
    idx: int
    parent: int
    depth: int
    pos: int
    tok: int
    target: int
    path: list[int]
    children: dict[int, int] = field(default_factory=dict)
    d_slot: int = -1
    q_slot: int = -1


@dataclass
class DraftTree:
    tid: int
    gap: Gap
    dir: int
    anchor_pos: int
    anchor_tok: int
    start_pos: int
    nodes: list[TreeNode] = field(default_factory=list)
    depth1: dict[int, int] = field(default_factory=dict)

    def chain(self) -> list[TreeNode]:
        if len(self.depth1) > 1 or any(len(node.children) > 1 for node in self.nodes):
            raise ValueError("Draft tree is not a single chain")
        return self.nodes


@dataclass
class DraftPlan:
    gaps: list[Gap]
    trees: list[DraftTree]


def _anchor(gap: Gap, direction: int) -> int:
    if direction == 1:
        return gap.left_anchor
    if gap.right_anchor is None:
        raise ValueError("A left tree requires a right anchor")
    return gap.right_anchor


def build_tree(
    tid: int,
    gap: Gap,
    direction: int,
    x: np.ndarray,
    budget: int,
    tables: NeighborTables,
    prev: PrevMarginals,
    config: dict[str, Any],
    *, changes: RankingChanges | None = None,
) -> tuple[DraftTree, int]:
    anchor_pos = _anchor(gap, direction)
    tree = DraftTree(
        tid,
        gap,
        direction,
        anchor_pos,
        int(x[anchor_pos]),
        anchor_pos + direction,
    )
    template = config.get("template", [])
    template_to_node: dict[int, int] = {}
    candidate_cache: dict[int, list[int]] = {}

    for template_idx, pair in enumerate(template):
        if budget < 2:
            break
        parent_template, rank = map(int, pair)
        if parent_template == -1:
            pos = tree.start_pos
            parent_token = tree.anchor_tok
            parent_idx, depth, parent_path = -1, 1, []
        else:
            if parent_template not in template_to_node:
                continue
            parent = tree.nodes[template_to_node[parent_template]]
            pos = parent.target
            parent_token = parent.tok
            parent_idx, depth, parent_path = parent.idx, parent.depth + 1, parent.path

        target = pos + direction
        if not gap.l <= target <= gap.r:
            continue
        if parent_template not in candidate_cache:
            candidate_cache[parent_template] = candidates(
                parent_token, pos, direction, tables, prev, config, depth=depth, changes=changes
            )
        choices = candidate_cache[parent_template]
        if rank < 0 or rank >= len(choices):
            continue

        idx = len(tree.nodes)
        node = TreeNode(
            idx,
            parent_idx,
            depth,
            pos,
            choices[rank],
            target,
            parent_path + [idx],
        )
        tree.nodes.append(node)
        template_to_node[template_idx] = idx
        budget -= 2
        (tree.depth1 if parent_idx == -1 else tree.nodes[parent_idx].children)[node.tok] = idx

    return tree, budget


def prepare_trees(
    x: np.ndarray,
    gaps: list[Gap],
    tables: NeighborTables,
    prev: PrevMarginals,
    config: dict[str, Any],
    *, ranking_changes: dict[int, RankingChanges] | None = None,
) -> DraftPlan:
    trees: list[DraftTree] = []
    budget = int(config.get("max_extra_tokens", 96))
    max_trees = int(config.get("max_trees", 8))
    mask_id = int(config.get("mask_id", tables.mask_id))
    for gap in gaps:
        for direction in (1, -1):
            if direction == -1 and (
                gap.right_anchor is None or not config.get("use_left_tree", True)
            ):
                continue
            if len(trees) >= max_trees or budget < 2:
                return DraftPlan(gaps, trees)
            tree, budget = build_tree(
                len(trees), gap, direction, x, budget, tables, prev, config,
                changes=ranking_changes[direction] if ranking_changes is not None else None,
            )
            if tree.nodes:
                if any(node.tok == mask_id for node in tree.nodes):
                    raise AssertionError("A draft node cannot contain MASK")
                trees.append(tree)
    return DraftPlan(gaps, trees)


def make_chain_tree(
    gap: Gap,
    direction: int,
    anchor_pos: int,
    anchor_tok: int,
    toks: list[int],
) -> DraftTree:
    if direction not in {-1, 1}:
        raise ValueError("direction must be +1 or -1")
    tree = DraftTree(
        0, gap, direction, anchor_pos, anchor_tok, anchor_pos + direction
    )
    parent, parent_path = -1, []
    for token in toks:
        pos = tree.start_pos if not tree.nodes else tree.nodes[-1].target
        target = pos + direction
        if not gap.l <= target <= gap.r:
            raise ValueError(f"Chain node target {target} falls outside gap {gap}")
        idx = len(tree.nodes)
        node = TreeNode(idx, parent, idx + 1, pos, int(token), target, parent_path + [idx])
        tree.nodes.append(node)
        (tree.depth1 if parent == -1 else tree.nodes[parent].children)[node.tok] = idx
        parent, parent_path = idx, node.path
    return tree


def oracle_reach(tree: DraftTree, final: np.ndarray) -> list[int]:
    position, children, reached = tree.start_pos, tree.depth1, []
    while True:
        if position < 0 or position >= len(final):
            break
        reached.append(position)
        node_idx = children.get(int(final[position]))
        if node_idx is None:
            break
        node = tree.nodes[node_idx]
        position, children = node.target, node.children
    return reached
