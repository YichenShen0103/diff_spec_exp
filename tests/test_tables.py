import numpy as np
import pytest

from dlmsd.spec.tables import NeighborTables, PrevMarginals, TopK


def test_write_batch_last_write_wins_and_replaces_the_whole_row():
    tables = NeighborTables(vocab_size=16, table_k=3, mask_id=15)
    tables.S[2] = [8, 9, 10]

    tables.write_batch([("S", 2, [1, 3, 4]), ("S", 2, [5])])

    np.testing.assert_array_equal(tables.S[2], [5, -1, -1])


def test_write_batch_rejects_mask_rows_and_invalid_tokens():
    tables = NeighborTables(vocab_size=16, table_k=2, mask_id=15)

    with pytest.raises(AssertionError):
        tables.write_batch([("S", 15, [1])])
    with pytest.raises(ValueError):
        tables.write_batch([("Pd", 2, [16])])


def test_prev_marginals_set_get_and_clear():
    previous = PrevMarginals()
    previous.set(23, [4, 2], [0.8, 0.2])

    value = previous.get(23)
    assert isinstance(value, TopK)
    np.testing.assert_array_equal(value.tok, [4, 2])
    np.testing.assert_allclose(value.p, [0.8, 0.2])
    assert previous.get(24) is None

    value.tok[0] = 9
    assert previous.get(23).tok[0] == 4
    previous.clear()
    assert previous.get(23) is None


def test_scored_ema_averages_same_step_and_clones_all_state():
    tables = NeighborTables(40, 3, 39, table_update="ema", ema_new_weight=0.2)
    tables.S[1] = [10, 20, -1]
    tables.S_acc[1] = [0.7, 0.3, 0]
    tables.S_prob[1] = [0.5, 0.5, 0]
    tables.write_scored_batch([("S", 1, [30, 20], [0.85, 0.15]), ("S", 1, [30, 20], [0.95, 0.05])])
    np.testing.assert_allclose(tables.S_acc[1], [0.56, 0.26, 0.18], atol=1e-6)
    assert abs(sum(tables.read_probs("S", 1).values()) - 1) < 1e-6
    copied = tables.clone()
    assert not np.shares_memory(tables.S, copied.S)
    assert not np.shares_memory(tables.S_prob, copied.S_prob)
    np.testing.assert_array_equal(copied.S_acc, tables.S_acc)


def test_scored_replace_uses_last_observation_and_preserves_empty_rows():
    tables = NeighborTables(40, 3, 39, table_update="replace")
    tables.write_scored_batch([("Pd", 2, [10, 20], [0.1, 0.9]), ("Pd", 2, [30, 20], [0.95, 0.05])])
    np.testing.assert_array_equal(tables.Pd[2], [30, 20, -1])
    assert tables.read_probs("S", 2) == {}
