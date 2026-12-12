from __future__ import annotations

from collections import defaultdict
from typing import Any

from dlmsd.spec.tables import NeighborTables, PrevMarginals


def candidates(
    ptok: int,
    pos: int,
    direction: int,
    tables: NeighborTables,
    prev: PrevMarginals,
    config: dict[str, Any],
) -> list[int]:
    if direction not in {-1, 1}:
        raise ValueError("direction must be +1 (right) or -1 (left)")
    source = config.get("cand_source", "mix")
    if source not in {"table", "marg", "mix"}:
        raise ValueError(f"Unknown candidate source {source!r}")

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
