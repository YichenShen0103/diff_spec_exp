from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Gap:
    l: int
    r: int
    left_anchor: int
    right_anchor: int | None


def find_gaps(x: np.ndarray, bs: int, be: int, mask_id: int = 126336) -> list[Gap]:
    """Return maximal masked spans in [bs, be), ordered by their left edge."""
    if bs < 0 or be < bs or be > len(x):
        raise ValueError(f"Invalid block [{bs}, {be}) for sequence of length {len(x)}")
    gaps: list[Gap] = []
    pos = bs
    while pos < be:
        if int(x[pos]) != mask_id:
            pos += 1
            continue
        left = pos
        while pos + 1 < be and int(x[pos + 1]) == mask_id:
            pos += 1
        right = pos
        gaps.append(
            Gap(
                left,
                right,
                left - 1,
                right + 1 if right + 1 < be else None,
            )
        )
        pos += 1
    return gaps
