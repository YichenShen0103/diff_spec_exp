from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from dlmsd.decoding.engine import DecodeState, StepPredictions
from dlmsd.spec.candidates import candidates
from dlmsd.spec.gaps import Gap, find_gaps
from dlmsd.spec.tables import NeighborTables, PrevMarginals
from dlmsd.spec.tree import oracle_reach, prepare_trees


class GapStatsHook:
    """Collect M2 oracle/candidate statistics and update base-only retrieval state."""

    def __init__(
        self,
        vocab_size: int,
        mask_id: int,
        drafter_config: dict[str, Any],
    ) -> None:
        self.mask_id = int(mask_id)
        self.config = dict(drafter_config)
        self.config["mask_id"] = self.mask_id
        self.tables = NeighborTables(vocab_size, int(self.config["table_k"]), self.mask_id)
        self.prev = PrevMarginals()
        self.gap_lengths: Counter[int] = Counter()
        self.gap_count = 0
        self.internal_gap_count = 0
        self.step_count = 0
        self.right_reachable_steps = 0
        self.extra_potential: list[int] = []
        self.tree_count: Counter[int] = Counter()
        self.node_count: Counter[int] = Counter()
        self.candidate_hits: dict[str, list[int]] = {
            f"{direction}.d{depth}.{source}.k{k}": [0, 0]
            for direction in ("right", "left")
            for depth in range(1, 5)
            for source in ("table", "marg", "mix")
            for k in (1, 4, 8)
        }
        self.reset_tables_per_sample = bool(
            self.config.get("reset_tables_per_sample", False)
        )
        self._final: np.ndarray | None = None
        self._sample_events: list[dict[str, Any]] = []
        self._sample_tables: NeighborTables | None = None
        self._snapshot: tuple[Any, ...] | None = None

    def begin_sample(self, final: np.ndarray) -> None:
        self.prev.clear()
        self._sample_tables = NeighborTables(
            self.tables.S.shape[0], self.tables.table_k, self.mask_id
        )
        if not self.reset_tables_per_sample:
            self._sample_tables.S[:] = self.tables.S
            self._sample_tables.Pd[:] = self.tables.Pd
        self._snapshot = (
            self.gap_lengths.copy(),
            self.gap_count,
            self.internal_gap_count,
            self.step_count,
            self.right_reachable_steps,
            self.extra_potential.copy(),
            self.tree_count.copy(),
            self.node_count.copy(),
            {key: value.copy() for key, value in self.candidate_hits.items()},
        )
        self._final = final
        self._sample_events = []

    def on_step(
        self,
        state: DecodeState,
        predictions: StepPredictions,
        commits: dict[int, tuple[int, str]],
    ) -> None:
        if self._final is None:
            raise RuntimeError("begin_sample must be called before recording steps")
        if self._sample_tables is None:
            raise RuntimeError("Sample-local neighbor tables are unavailable")
        gaps = find_gaps(state.x, state.bs, state.be, self.mask_id)
        trees = prepare_trees(state.x, gaps, self._sample_tables, self.prev, self.config)
        step_candidate_hits: dict[str, list[int]] = {}
        gap_candidate_hits_by_gap: dict[Gap, dict[str, list[int]]] = {}
        gap_details: list[dict[str, Any]] = []

        for gap in gaps:
            self.gap_count += 1
            self.gap_lengths[gap.r - gap.l + 1] += 1
            if gap.right_anchor is not None:
                self.internal_gap_count += 1
            gap_candidate_hits: dict[str, list[int]] = {}
            for direction, direction_name in ((1, "right"), (-1, "left")):
                if direction == -1 and gap.right_anchor is None:
                    continue
                for depth in range(1, min(4, gap.r - gap.l + 1) + 1):
                    position = gap.l + depth - 1 if direction == 1 else gap.r - depth + 1
                    parent_token = int(self._final[position - direction])
                    target = int(self._final[position])
                    for source in ("table", "marg", "mix"):
                        source_config = dict(self.config, cand_source=source)
                        proposed = candidates(
                            parent_token,
                            position,
                            direction,
                            self._sample_tables,
                            self.prev,
                            source_config,
                        )
                        for k in (1, 4, 8):
                            key = f"{direction_name}.d{depth}.{source}.k{k}"
                            count = step_candidate_hits.setdefault(key, [0, 0])
                            gap_count = gap_candidate_hits.setdefault(key, [0, 0])
                            count[1] += 1
                            gap_count[1] += 1
                            if target in proposed[:k]:
                                count[0] += 1
                                gap_count[0] += 1
            gap_candidate_hits_by_gap[gap] = gap_candidate_hits

        all_reached: set[int] = set()
        right_has_depth_two = False
        for gap in gaps:
            gap_trees = [tree for tree in trees.trees if tree.gap is gap]
            gap_reached: set[int] = set()
            gap_right_has_depth_two = False
            gap_right_reach_lengths: list[int] = []
            for tree in gap_trees:
                reached = oracle_reach(tree, self._final)
                gap_reached.update(reached)
                if tree.dir == 1:
                    gap_right_reach_lengths.append(len(reached))
                    if len(reached) >= 2:
                        gap_right_has_depth_two = True
            all_reached.update(gap_reached)
            right_has_depth_two |= gap_right_has_depth_two
            gap_details.append(
                {
                    "span": [gap.l, gap.r],
                    "length": gap.r - gap.l + 1,
                    "has_right_anchor": gap.right_anchor is not None,
                    "candidate_hits": gap_candidate_hits_by_gap[gap],
                    "tree_count": len(gap_trees),
                    "internal_nodes": sum(len(tree.nodes) for tree in gap_trees),
                    "oracle_reachable_right_lengths": gap_right_reach_lengths,
                    "oracle_reachable_right_ge_2": gap_right_has_depth_two,
                    "extra_potential": len(gap_reached.difference(commits)),
                }
            )
        potential = len(all_reached.difference(commits))
        self.step_count += 1
        self.right_reachable_steps += int(right_has_depth_two)
        self.extra_potential.append(potential)
        self.tree_count[len(trees.trees)] += 1
        self.node_count[sum(len(tree.nodes) for tree in trees.trees)] += 1
        for key, counts in step_candidate_hits.items():
            total = self.candidate_hits[key]
            total[0] += counts[0]
            total[1] += counts[1]

        self._sample_events.append(
            {
                "block": [state.bs, state.be],
                "step_in_block": state.step_in_block,
                "gaps": gap_details,
                "tree_count": len(trees.trees),
                "internal_nodes": sum(len(tree.nodes) for tree in trees.trees),
                "oracle_reachable_right_ge_2": right_has_depth_two,
                "extra_potential": potential,
                "candidate_hits": step_candidate_hits,
            }
        )

        self._update_tables(state, predictions)

    def _update_tables(self, state: DecodeState, predictions: StepPredictions) -> None:
        if self._sample_tables is None:
            raise RuntimeError("Sample-local neighbor tables are unavailable")
        writes: list[tuple[str, int, list[int]]] = []
        table_k = int(self.config["table_k"])
        marg_k = int(self.config["marg_k"])
        for position in sorted(predictions.base):
            top = predictions.base[position]
            if position - 1 >= 0 and state.x[position - 1] != self.mask_id:
                writes.append(("S", int(state.x[position - 1]), top.tok[:table_k]))
            if position + 1 < state.N and state.x[position + 1] != self.mask_id:
                writes.append(("Pd", int(state.x[position + 1]), top.tok[:table_k]))
            self.prev.set(position, top.tok[:marg_k], top.p[:marg_k])
        self._sample_tables.write_batch(writes)

    def end_sample(self, consistent: bool) -> list[dict[str, Any]]:
        if self._snapshot is None or self._sample_tables is None:
            raise RuntimeError("No active sample to finish")
        if consistent:
            self.tables = self._sample_tables
        else:
            (
                self.gap_lengths,
                self.gap_count,
                self.internal_gap_count,
                self.step_count,
                self.right_reachable_steps,
                self.extra_potential,
                self.tree_count,
                self.node_count,
                self.candidate_hits,
            ) = self._snapshot
        self._final = None
        self._sample_tables = None
        self._snapshot = None
        self.prev.clear()
        return self._sample_events

    def to_dict(self) -> dict[str, Any]:
        rates = {
            key: {
                "hits": hits,
                "total": total,
                "rate": hits / total if total else None,
            }
            for key, (hits, total) in sorted(self.candidate_hits.items())
        }
        potentials = np.asarray(self.extra_potential, dtype=np.float64)
        return {
            "steps": self.step_count,
            "gap_count": self.gap_count,
            "gap_length_histogram": dict(sorted(self.gap_lengths.items())),
            "internal_gap_fraction": (
                self.internal_gap_count / self.gap_count if self.gap_count else 0.0
            ),
            "candidate_hit_rates": rates,
            "mean_trees_per_step": (
                sum(count * steps for count, steps in self.tree_count.items())
                / self.step_count
                if self.step_count
                else 0.0
            ),
            "mean_internal_nodes_per_step": (
                sum(count * steps for count, steps in self.node_count.items())
                / self.step_count
                if self.step_count
                else 0.0
            ),
            "right_oracle_reachable_ge_2_fraction": (
                self.right_reachable_steps / self.step_count if self.step_count else 0.0
            ),
            "extra_potential": {
                "mean": float(potentials.mean()) if len(potentials) else 0.0,
                "median": float(np.median(potentials)) if len(potentials) else 0.0,
                "histogram": dict(sorted(Counter(map(int, potentials)).items())),
            },
        }
