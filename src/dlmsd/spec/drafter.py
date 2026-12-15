from __future__ import annotations

from typing import Any


from dlmsd.spec.accept import accept
from dlmsd.spec.candidates import RankingChanges
from dlmsd.spec.gaps import find_gaps
from dlmsd.spec.tables import NeighborTables, PrevMarginals
from dlmsd.spec.tree import DraftPlan, prepare_trees


class TreeDrafter:
    """Maintain retrieval tables and draft/accept trees for one evaluation run."""

    def __init__(self, vocab_size: int, config: dict[str, Any], mask_id: int, *, fast_ema: bool = False) -> None:
        self.config = dict(config)
        self.mask_id = int(mask_id)
        self.config["mask_id"] = self.mask_id
        self.tables = NeighborTables(
            vocab_size, int(self.config.get("table_k", 8)), self.mask_id,
            table_update=self.config.get("table_update", "replace"),
            ema_new_weight=self.config.get("ema_new_weight", 0.2),
            fast_ema=fast_ema,
        )
        self.prev = PrevMarginals(fast_ema=fast_ema)
        self.initial_tables = self.tables.clone()
        self.ranking_changes = {}

    def reset_sample(self) -> None:
        self.prev.clear()
        if self.config.get("mix_scoring") == "probability" and self.config.get("cand_source", "mix") == "mix":
            self.ranking_changes = {direction: RankingChanges() for direction in (1, -1)}
        if self.config.get("reset_tables_per_sample", False):
            self.tables = self.initial_tables.clone()

    def prepare(self, state: Any) -> DraftPlan:
        gaps = find_gaps(state.x, state.bs, state.be, self.mask_id)
        return prepare_trees(state.x, gaps, self.tables, self.prev, self.config,
                             ranking_changes=self.ranking_changes or None)

    def accept(
        self,
        plan: DraftPlan,
        predictions: Any,
        commits: dict,
        walk_lengths: list[int] | None = None,
    ) -> list[int]:
        return accept(plan, predictions, commits, self.config, walk_lengths)

    def update(self, state: Any, plan: DraftPlan, predictions: Any) -> None:
        writes = []
        scored = self.config.get("mix_scoring", "rank") == "probability"
        table_k = int(self.config.get("table_k", self.tables.table_k))
        marg_k = int(self.config.get("marg_k", table_k))
        for position in sorted(predictions.base):
            top = predictions.base[position]
            if position > 0 and int(state.x[position - 1]) != self.mask_id:
                writes.append(("S", int(state.x[position - 1]), top.tok[:table_k], top.p[:table_k]) if scored else ("S", int(state.x[position - 1]), top.tok[:table_k]))
            if position + 1 < state.N and int(state.x[position + 1]) != self.mask_id:
                writes.append(("Pd", int(state.x[position + 1]), top.tok[:table_k], top.p[:table_k]) if scored else ("Pd", int(state.x[position + 1]), top.tok[:table_k]))
            self.prev.set(position, top.tok[:marg_k], top.p[:marg_k])

        for tree in plan.trees:
            table_name = "S" if tree.dir == 1 else "Pd"
            for node in tree.nodes:
                top = predictions.q[(tree.tid, node.idx)]
                writes.append((table_name, node.tok, top.tok[:table_k], top.p[:table_k]) if scored else (table_name, node.tok, top.tok[:table_k]))
        (self.tables.write_scored_batch if scored else self.tables.write_batch)(writes)
