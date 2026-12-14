from __future__ import annotations

from typing import Any


def summarize_samples(samples: list[dict[str, Any]], dataset: str, method: str) -> dict[str, Any]:
    count = len(samples)
    total_nfe = sum(sample["nfe"] for sample in samples)
    total_committed = sum(sample["n_committed"] for sample in samples)
    total_effective = sum(sample["n_eff"] for sample in samples)
    total_time = sum(sample["time_s"] for sample in samples)
    correct = sum(bool(sample["correct"]) for sample in samples)
    tree_commits = sum(sample.get("tree_commits", 0) for sample in samples)
    extras = sum(sample.get("extras", 0) for sample in samples)
    summary = {
        "dataset": dataset,
        "method": method,
        "n": count,
        "accuracy": correct / count if count else 0.0,
        "mean_nfe": total_nfe / count if count else 0.0,
        "tpf": total_committed / total_nfe if total_nfe else 0.0,
        "tpf_eff": total_effective / total_nfe if total_nfe else 0.0,
        "mean_time_s": total_time / count if count else 0.0,
        "tok_per_s": total_effective / total_time if total_time else 0.0,
        "tree_commit_fraction": tree_commits / total_committed if total_committed else 0.0,
        "mean_extras_per_forward": extras / total_nfe if total_nfe else 0.0,
        "mean_tree_steps": (
            sum(sample.get("tree_steps", 0) for sample in samples) / count
            if count
            else 0.0
        ),
        "mean_trees_per_sample": (
            sum(sample.get("tree_count", 0) for sample in samples) / count
            if count
            else 0.0
        ),
        "mean_tree_nodes_per_sample": (
            sum(sample.get("tree_nodes", 0) for sample in samples) / count
            if count
            else 0.0
        ),
    }
    if samples and all("deep_ranking_changes" in sample for sample in samples):
        directions = {}
        for direction in ("right", "left"):
            counts = [sample["deep_ranking_changes"][direction] for sample in samples]
            changed = sum(row["changed"] for row in counts)
            eligible = sum(row["eligible"] for row in counts)
            directions[direction] = {
                "changed": changed, "eligible": eligible,
                "rate": changed / eligible if eligible else None,
            }
        summary["deep_ranking_changes"] = directions
    return summary
