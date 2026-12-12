import numpy as np

from dlmsd.spec.candidates import candidates
from dlmsd.spec.tables import NeighborTables, PrevMarginals


def test_candidate_sources_score_rank_and_break_ties_by_token_id():
    tables = NeighborTables(vocab_size=32, table_k=3, mask_id=31)
    tables.S[5] = [9, 4, -1]
    previous = PrevMarginals()
    previous.set(7, [4, 2], [0.5, 0.25])

    assert candidates(5, 7, 1, tables, previous, {"cand_source": "table"}) == [9, 4]
    assert candidates(5, 7, 1, tables, previous, {"cand_source": "marg"}) == [4, 2]
    # token 4 ties: its marginal score and the rank-1 table score are both 0.5.
    assert candidates(5, 7, 1, tables, previous, {"cand_source": "mix"}) == [4, 9, 2]


def test_candidates_ignore_uninitialized_and_mask_entries():
    tables = NeighborTables(vocab_size=16, table_k=3, mask_id=15)
    tables.Pd[4] = [7, 15, -1]

    assert candidates(4, 2, -1, tables, PrevMarginals(), {"cand_source": "table"}) == [7]
