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
