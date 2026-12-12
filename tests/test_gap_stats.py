import numpy as np
import torch

from dlmsd.analysis.gap_stats import GapStatsHook
from dlmsd.decoding.engine import DecodeState, StepPredictions
from dlmsd.spec.tables import TopK


def _hook() -> GapStatsHook:
    config = {
        "template": [[-1, 0], [0, 0]],
        "table_k": 8,
        "marg_k": 8,
        "cand_source": "mix",
        "w_table": 1.0,
        "w_marg": 1.0,
        "max_extra_tokens": 8,
        "max_trees": 8,
        "use_left_tree": True,
        "reset_tables_per_sample": False,
    }
    hook = GapStatsHook(32, 31, config)
    hook.tables.S[10, :2] = [11, 12]
    hook.tables.S[11, 0] = 13
    return hook


def test_gap_stats_collects_oracle_potential_from_preupdate_tables():
    hook = _hook()
    x = np.asarray([10, 31, 31, 31, 31], dtype=np.int64)
    final = np.asarray([10, 11, 13, 14, 15], dtype=np.int64)
    state = DecodeState(x, torch.as_tensor(x).unsqueeze(0), 1, 5, bs=1, be=5)
    predictions = StepPredictions(
        {
            position: TopK(np.asarray([11, 12]), np.asarray([0.8, 0.2]))
            for position in range(1, 5)
        }
    )
    commits = {4: (15, "base")}

    hook.begin_sample(final)
    hook.on_step(state, predictions, commits)
    hook.end_sample(consistent=True)
    summary = hook.to_dict()

    assert summary["steps"] == 1
    assert summary["gap_count"] == 1
    assert summary["gap_length_histogram"] == {4: 1}
    assert summary["right_oracle_reachable_ge_2_fraction"] == 1.0
    assert summary["extra_potential"]["mean"] == 3.0


def test_inconsistent_trajectory_discards_sample_statistics_and_table_updates():
    hook = _hook()
    x = np.asarray([10, 31, 31, 31, 31], dtype=np.int64)
    final = np.asarray([10, 11, 13, 14, 15], dtype=np.int64)
    state = DecodeState(x, torch.as_tensor(x).unsqueeze(0), 1, 5, bs=1, be=5)
    predictions = StepPredictions(
        {1: TopK(np.asarray([11]), np.asarray([1.0]))}
    )

    hook.begin_sample(final)
    hook.on_step(state, predictions, {})
    hook.end_sample(consistent=False)

    assert hook.to_dict()["steps"] == 0
    assert hook.tables.S[10, 0] == 11
    assert hook.tables.S[10, 1] == 12


def test_multiple_gap_events_match_step_candidate_hit_totals():
    hook = _hook()
    x = np.asarray([10, 31, 20, 31, 31], dtype=np.int64)
    final = np.asarray([10, 11, 20, 13, 14], dtype=np.int64)
    state = DecodeState(x, torch.as_tensor(x).unsqueeze(0), 1, 5, bs=1, be=5)
    predictions = StepPredictions(
        {
            position: TopK(np.asarray([11, 12]), np.asarray([0.8, 0.2]))
            for position in (1, 3, 4)
        }
    )

    hook.begin_sample(final)
    hook.on_step(state, predictions, {})
    events = hook.end_sample(consistent=True)

    assert len(events[0]["gaps"]) == 2
    for key, step_counts in events[0]["candidate_hits"].items():
        gap_counts = [
            gap["candidate_hits"][key]
            for gap in events[0]["gaps"]
            if key in gap["candidate_hits"]
        ]
        assert [sum(count[index] for count in gap_counts) for index in (0, 1)] == step_counts
