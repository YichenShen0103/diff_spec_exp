from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class TopK:
    tok: np.ndarray
    p: np.ndarray

    def __post_init__(self) -> None:
        if self.tok.ndim != 1 or self.p.ndim != 1 or len(self.tok) != len(self.p):
            raise ValueError("TopK tokens and probabilities must be equal-length vectors")


class NeighborTables:
    def __init__(self, vocab_size: int, table_k: int, mask_id: int = 126336) -> None:
        if vocab_size <= 0 or table_k <= 0:
            raise ValueError("vocab_size and table_k must be positive")
        self.table_k = int(table_k)
        self.mask_id = int(mask_id)
        self.S = np.full((vocab_size, table_k), -1, dtype=np.int32)
        self.Pd = np.full((vocab_size, table_k), -1, dtype=np.int32)

    def write_batch(self, writes: Iterable[tuple[str, int, Iterable[int]]]) -> None:
        final: dict[tuple[str, int], np.ndarray] = {}
        for name, row, toks in writes:
            if name not in {"S", "Pd"}:
                raise ValueError(f"Unknown neighbor table {name!r}")
            row = int(row)
            table = getattr(self, name)
            if row == self.mask_id:
                raise AssertionError("MASK cannot be used as a neighbor-table row")
            if row < 0 or row >= table.shape[0]:
                raise IndexError(f"Neighbor-table row {row} is outside the vocabulary")
            values = np.asarray(list(toks)[: self.table_k], dtype=np.int64)
            if np.any(values < 0) or np.any(values >= table.shape[0]):
                raise ValueError("Neighbor-table tokens must be vocabulary ids")
            padded = np.full(self.table_k, -1, dtype=np.int32)
            padded[: len(values)] = values.astype(np.int32, copy=False)
            final[(name, row)] = padded
        for (name, row), values in final.items():
            getattr(self, name)[row] = values


class PrevMarginals:
    def __init__(self) -> None:
        self._values: dict[int, TopK] = {}

    def set(self, pos: int, tok: Iterable[int], p: Iterable[float]) -> None:
        tokens = np.asarray(list(tok), dtype=np.int32)
        probabilities = np.asarray(list(p), dtype=np.float32)
        self._values[int(pos)] = TopK(tokens, probabilities)

    def get(self, pos: int) -> TopK | None:
        value = self._values.get(int(pos))
        if value is None:
            return None
        return TopK(value.tok.copy(), value.p.copy())

    def clear(self) -> None:
        self._values.clear()
