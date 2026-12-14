from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from dlmsd.spec.tables import NeighborTables, PrevMarginals


@dataclass
class RankingChanges:
    changed: int = 0
    eligible: int = 0


def candidates(
    ptok: int,
    pos: int,
    direction: int,
    tables: NeighborTables,
    prev: PrevMarginals,
    config: dict[str, Any],
    *, depth: int | None = None, changes: RankingChanges | None = None,
) -> list[int]:
    if direction not in {-1, 1}:
        raise ValueError("direction must be +1 (right) or -1 (left)")
    source = config.get("cand_source", "mix")
    if source not in {"table", "marg", "mix"}:
        raise ValueError(f"Unknown candidate source {source!r}")

    if config.get("depth1_source", "inherit") == "marg" and depth == 1:
        source = "marg"
    if config.get("mix_scoring", "rank") == "probability" and source == "mix":
        marginal = prev.get(pos)
        m = {} if marginal is None else {int(t): float(p) for t, p in zip(marginal.tok, marginal.p) if 0 <= int(t) < tables.S.shape[0] and int(t) != tables.mask_id and np.isfinite(p) and p > 0}
        total = sum(m.values())
        if total:
            m = {t: p / total for t, p in m.items()}
        tab = tables.read_probs("S" if direction == 1 else "Pd", int(ptok))
        if not m:
            scores = tab
        elif not tab:
            scores = m
        else:
            scores = {t: float(config.get("w_marg", 0.6))*m.get(t, 0.0) + float(config.get("w_table", 0.4))*tab.get(t, 0.0) for t in set(m) | set(tab)}
        ordered = sorted(scores, key=lambda t: (-scores[t], t))
        if changes is not None and depth is not None and depth >= 2 and m and tab:
            marginal_first = min(m, key=lambda t: (-m[t], t))
            changes.eligible += 1
            changes.changed += int(ordered[0] != marginal_first)
        return ordered

    scores: defaultdict[int, float] = defaultdict(float)
    if source in {"table", "mix"}:
        row = (tables.S if direction == 1 else tables.Pd)[int(ptok)]
        for rank, candidate in enumerate(row):
            candidate = int(candidate)
            if candidate >= 0 and candidate != tables.mask_id:
                scores[candidate] += float(config.get("w_table", 1.0)) / (rank + 1)

    if source in {"marg", "mix"}:
        marginal = prev.get(pos)
        if marginal is not None:
            for candidate, probability in zip(marginal.tok, marginal.p):
                candidate = int(candidate)
                if candidate != tables.mask_id:
                    scores[candidate] += float(config.get("w_marg", 1.0)) * float(probability)

    return [
        token
        for token, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]
