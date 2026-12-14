from types import SimpleNamespace

import numpy as np

from dlmsd.eval.metrics import summarize_samples
from dlmsd.spec.drafter import TreeDrafter


def test_deep_rank_counts_each_parent_once_in_its_direction():
    config = {
        "template": [[-1, 0], [0, 0], [0, 1], [1, 0]],
        "mix_scoring": "probability", "cand_source": "mix",
        "w_marg": 0.6, "w_table": 0.4, "table_update": "ema",
    }
    drafter = TreeDrafter(32, config, mask_id=31)
    drafter.reset_sample()
    drafter.tables.write_scored_batch([
        ("S", 1, [5], [1]), ("Pd", 1, [5], [1]),
        ("S", 5, [20], [1]), ("Pd", 5, [10], [1]),
        ("S", 20, [8], [1]),
    ])
    for pos in (1, 5):
        drafter.prev.set(pos, [5], [1])
    for pos in (2, 4):
        drafter.prev.set(pos, [20, 10], [0.25, 0.25])
    state = SimpleNamespace(x=np.array([1, 31, 31, 31, 31, 31, 1]), bs=0, be=7)
    plan = drafter.prepare(state)
    right, left = plan.trees
    assert [node.tok for node in right.nodes] == [5, 20, 10, 8]
    assert [node.tok for node in left.nodes] == [5, 10, 20]
    assert vars(drafter.ranking_changes[1]) == {"changed": 1, "eligible": 1}
    assert vars(drafter.ranking_changes[-1]) == {"changed": 0, "eligible": 1}
    drafter.reset_sample()
    assert all(count.eligible == count.changed == 0 for count in drafter.ranking_changes.values())


def test_deep_rank_summary_pools_candidate_lists_and_handles_empty_direction():
    samples = [
        dict(nfe=1, n_committed=1, n_eff=1, time_s=1, correct=True,
             deep_ranking_changes={"left": {"eligible": 0, "changed": 0},
                                   "right": {"eligible": n, "changed": k}})
        for n, k in ((1, 1), (9, 0))
    ]
    result = summarize_samples(samples, "gsm8k", "ours_mix_v2")["deep_ranking_changes"]
    assert result["right"] == {"changed": 1, "eligible": 10, "rate": 0.1}
    assert result["left"] == {"changed": 0, "eligible": 0, "rate": None}
