from __future__ import annotations

from typing import Any

from dlmsd.spec.tree import DraftPlan, DraftTree


def _touches_other_tree(
    position: int,
    tree_id: int,
    commits: dict[int, tuple[int, int | str]],
) -> bool:
    return any(
        neighbor in commits and commits[neighbor][1] not in ("base", tree_id)
        for neighbor in (position - 1, position + 1)
    )


def walk(
    tree: DraftTree,
    predictions: Any,
    commits: dict[int, tuple[int, int | str]],
    config: dict[str, Any],
) -> list[int]:
    position = tree.start_pos
    distribution = predictions.base[position]
    children = tree.depth1
    added: list[int] = []

    while True:
        if position in commits:
            token, owner = commits[position]
            if owner not in ("base", tree.tid):
                break
        else:
            token = int(distribution.tok[0])
            confidence = float(distribution.p[0])
            if confidence < float(config["tau_spec"]):
                break
            if position == tree.start_pos and config.get("depth1_rule", "tau_spec") == "base_only":
                break
            if config.get("gap_policy", "no_touch") == "no_touch" and _touches_other_tree(
                position, tree.tid, commits
            ):
                break
            commits[position] = (token, tree.tid)
            added.append(position)

        node_idx = children.get(token)
        if node_idx is None:
            break
        node = tree.nodes[node_idx]
        position = node.target
        distribution = predictions.q[(tree.tid, node_idx)]
        children = node.children

    return added


def accept(
    plan: DraftPlan,
    predictions: Any,
    commits: dict[int, tuple[int, int | str]],
    config: dict[str, Any],
    walk_lengths: list[int] | None = None,
) -> list[int]:
    added: list[int] = []
    policy = config.get("gap_policy", "no_touch")
    for gap in plan.gaps:
        trees = [tree for tree in plan.trees if tree.gap is gap]
        if policy == "no_touch":
            for tree in trees:
                positions = walk(tree, predictions, commits, config)
                added.extend(positions)
                if walk_lengths is not None:
                    walk_lengths.append(len(positions))
        elif policy == "best_side":
            trials = []
            for tree in trees:
                trial_commits = dict(commits)
                trial_added = walk(tree, predictions, trial_commits, config)
                trials.append((len(trial_added), tree.dir == 1, tree))
            if trials:
                best = max(trials, key=lambda item: (item[0], item[1]))[2]
                positions = walk(best, predictions, commits, config)
                added.extend(positions)
                if walk_lengths is not None:
                    walk_lengths.append(len(positions))
        else:
            raise ValueError(f"Unknown gap policy {policy!r}")
    return added
