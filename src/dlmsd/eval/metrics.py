from __future__ import annotations

from typing import Any


def summarize_samples(samples: list[dict[str, Any]], dataset: str, method: str) -> dict[str, Any]:
    count = len(samples)
    total_nfe = sum(sample["nfe"] for sample in samples)
    total_committed = sum(sample["n_committed"] for sample in samples)
    total_effective = sum(sample["n_eff"] for sample in samples)
    total_time = sum(sample["time_s"] for sample in samples)
    correct = sum(bool(sample["correct"]) for sample in samples)
    return {
        "dataset": dataset,
        "method": method,
        "n": count,
        "accuracy": correct / count if count else 0.0,
        "mean_nfe": total_nfe / count if count else 0.0,
        "tpf": total_committed / total_nfe if total_nfe else 0.0,
        "tpf_eff": total_effective / total_nfe if total_nfe else 0.0,
        "mean_time_s": total_time / count if count else 0.0,
        "tok_per_s": total_effective / total_time if total_time else 0.0,
        "tree_commit_fraction": 0.0,
        "mean_extras_per_forward": 0.0,
    }
