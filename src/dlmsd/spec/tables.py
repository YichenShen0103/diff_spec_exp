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
    def __init__(self, vocab_size: int, table_k: int, mask_id: int = 126336, *, table_update: str = "replace", ema_new_weight: float = 0.2, fast_ema: bool = False) -> None:
        if vocab_size <= 0 or table_k <= 0:
            raise ValueError("vocab_size and table_k must be positive")
        self.table_k = int(table_k)
        self.mask_id = int(mask_id)
        self.S = np.full((vocab_size, table_k), -1, dtype=np.int32)
        self.Pd = np.full((vocab_size, table_k), -1, dtype=np.int32)
        self.table_update = table_update
        self.ema_new_weight = float(ema_new_weight)
        self.fast_ema = bool(fast_ema)
        self.S_acc = np.zeros((vocab_size, table_k), dtype=np.float32)
        self.Pd_acc = np.zeros((vocab_size, table_k), dtype=np.float32)
        self.S_prob = np.zeros((vocab_size, table_k), dtype=np.float32)
        self.Pd_prob = np.zeros((vocab_size, table_k), dtype=np.float32)

    def clone(self) -> "NeighborTables":
        result = NeighborTables(self.S.shape[0], self.table_k, self.mask_id,
                               table_update=self.table_update,
                               ema_new_weight=self.ema_new_weight, fast_ema=self.fast_ema)
        for name in ("S", "Pd", "S_acc", "Pd_acc", "S_prob", "Pd_prob"):
            getattr(result, name)[:] = getattr(self, name)
        return result

    def read_probs(self, name: str, row: int) -> dict[int, float]:
        if name not in {"S", "Pd"}:
            raise ValueError(f"Unknown neighbor table {name!r}")
        tokens = getattr(self, name)[int(row)]
        probs = getattr(self, name + "_prob")[int(row)]
        result = {int(t): float(p) for t, p in zip(tokens, probs) if t >= 0}
        if result and sum(result.values()) <= 0:
            raise ValueError(f"Non-empty {name}[{row}] row has no probabilities")
        return result

    def write_scored_batch(self, writes) -> None:
        if self.fast_ema and self.table_update == "ema" and self.table_k == 8:
            batch = list(writes)
            if self._write_scored_fast(batch):
                return
            writes = batch
        self._write_scored_reference(writes)

    def _write_scored_reference(self, writes) -> None:
        grouped = {}
        vocab_size = self.S.shape[0]
        for name, row, tok_ids, probabilities in writes:
            if name not in {"S", "Pd"}:
                raise ValueError(f"Unknown neighbor table {name!r}")
            row = int(row)
            if row == self.mask_id:
                raise ValueError("MASK cannot be used as a neighbor-table row")
            if not 0 <= row < vocab_size:
                raise IndexError(f"Neighbor-table row {row} is outside the vocabulary")
            toks = np.asarray(list(tok_ids), dtype=np.int64)
            probs = np.asarray(list(probabilities), dtype=np.float64)
            if len(toks) != len(probs) or len(toks) > self.table_k:
                raise ValueError("Scored neighbor tokens and probabilities must match and fit table_k")
            if np.any(toks < 0) or np.any(toks >= vocab_size):
                raise ValueError("Neighbor-table tokens must be vocabulary ids")
            if not np.all(np.isfinite(probs)) or np.any(probs < 0) or np.any(probs > 1):
                raise ValueError("Neighbor probabilities must be finite values in [0, 1]")
            if len(set(map(int, toks))) != len(toks):
                raise ValueError("A scored observation cannot repeat token ids")
            valid = [(int(t), float(p)) for t, p in zip(toks, probs)
                     if t != self.mask_id and p > 0]
            if valid:
                grouped.setdefault((name, row), []).append(dict(valid))
        for (name, row), observations in grouped.items():
            old_toks = getattr(self, name)[row]
            old_acc = getattr(self, name + "_acc")[row]
            old = {int(t): float(a) for t, a in zip(old_toks, old_acc) if t >= 0 and a > 0}
            if self.table_update == "replace":
                acc = observations[-1].copy()
            elif self.table_update == "ema":
                ids = set(old).union(*(obs.keys() for obs in observations))
                now = {t: sum(obs.get(t, 0.0) for obs in observations) / len(observations) for t in ids}
                alpha = self.ema_new_weight
                acc = now if not old else {t: (1-alpha)*old.get(t, 0.0) + alpha*now[t] for t in ids}
            else:
                raise ValueError(f"Unknown table_update {self.table_update!r}")
            acc = {t: v for t, v in acc.items() if v > 0}
            kept = sorted(acc, key=lambda t: (-acc[t], t))[:self.table_k]
            table = getattr(self, name); accum = getattr(self, name + "_acc"); probs = getattr(self, name + "_prob")
            table[row].fill(-1); accum[row].fill(0); probs[row].fill(0)
            if kept:
                values = np.asarray([acc[t] for t in kept], dtype=np.float64)
                weights = np.exp(values - values.max()); weights /= weights.sum()
                table[row, :len(kept)] = kept
                accum[row, :len(kept)] = values.astype(np.float32)
                probs[row, :len(kept)] = weights.astype(np.float32)

    def _write_scored_fast(self, batch) -> bool:
        """Return False before any mutation for unsupported or invalid observations."""
        grouped = {}
        vocab = self.S.shape[0]
        for item in batch:
            if not isinstance(item, (tuple, list)) or len(item) != 4:
                return False
            name, row, tokens, probs = item
            if not (isinstance(name, str) and name in ("S", "Pd")
                    and isinstance(row, (int, np.integer)) and 0 <= row < vocab
                    and row != self.mask_id and type(tokens) is np.ndarray
                    and tokens.dtype == np.int64 and tokens.shape == (8,)
                    and type(probs) is np.ndarray and probs.dtype == np.float32
                    and probs.shape == (8,)):
                return False
            ids, values = tokens.tolist(), probs.tolist()
            if (min(ids) < 0 or max(ids) >= vocab or len(set(ids)) != 8
                    or not all(0 <= p <= 1 for p in values)):
                return False
            obs = {t:p for t,p in zip(ids, values) if t != self.mask_id and p > 0}
            if obs:
                grouped.setdefault((name, int(row)), []).append((item, obs))

        duplicate_writes = []
        widths = {}
        alpha = self.ema_new_weight
        for (name, row), observations in grouped.items():
            if len(observations) > 1:
                duplicate_writes.extend(item for item, _ in observations)
                continue
            new = observations[0][1]
            ids = getattr(self, name)[row].tolist()
            values = getattr(self, name + "_acc")[row].tolist()
            old = {t:a for t,a in zip(ids, values) if t >= 0 and a > 0}
            acc = new if not old else {
                t: (1-alpha)*old.get(t, 0.) + alpha*new.get(t, 0.)
                for t in old.keys() | new.keys()
            }
            kept = sorted((t for t in acc if acc[t] > 0), key=lambda t: (-acc[t], t))[:8]
            widths.setdefault(len(kept), []).append((name, row, kept, [acc[t] for t in kept]))

        if duplicate_writes:
            self._write_scored_reference(duplicate_writes)
        for width, rows in widths.items():
            if width:
                values = np.asarray([r[3] for r in rows], dtype=np.float64)
                weights = np.exp(values - values.max(axis=1, keepdims=True))
                weights /= weights.sum(axis=1, keepdims=True)
            for i, (name, row, kept, scores) in enumerate(rows):
                tokens = getattr(self, name)[row]
                accum = getattr(self, name + "_acc")[row]
                probs = getattr(self, name + "_prob")[row]
                if width:
                    tokens[:width], accum[:width], probs[:width] = kept, scores, weights[i]
                if width < 8:
                    tokens[width:], accum[width:], probs[width:] = -1, 0, 0
        return True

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
    def __init__(self, *, fast_ema: bool = False) -> None:
        self.fast_ema = fast_ema
        self._values: dict[int, TopK] = {}

    def set(self, pos: int, tok: Iterable[int], p: Iterable[float]) -> None:
        tokens = tok.astype(np.int32, copy=True) if self.fast_ema and isinstance(tok, np.ndarray) else np.asarray(list(tok), dtype=np.int32)
        probabilities = p.astype(np.float32, copy=True) if self.fast_ema and isinstance(p, np.ndarray) else np.asarray(list(p), dtype=np.float32)
        self._values[int(pos)] = TopK(tokens, probabilities)

    def get(self, pos: int) -> TopK | None:
        value = self._values.get(int(pos))
        if value is None:
            return None
        return TopK(value.tok.copy(), value.p.copy())

    def clear(self) -> None:
        self._values.clear()
