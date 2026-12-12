import numpy as np

from dlmsd.spec.gaps import Gap, find_gaps


MASK = 126336


def test_find_gaps_returns_maximal_spans_and_block_local_anchors():
    tokens = np.asarray([8, MASK, MASK, 9, MASK, 10, MASK, MASK, MASK, 11])

    assert find_gaps(tokens, 1, 9) == [
        Gap(1, 2, 0, 3),
        Gap(4, 4, 3, 5),
        Gap(6, 8, 5, None),
    ]


def test_find_gaps_empty_block_and_invalid_ranges():
    tokens = np.asarray([8, 9, 10])

    assert find_gaps(tokens, 1, 2) == []
    try:
        find_gaps(tokens, 0, 4)
    except ValueError as exc:
        assert "Invalid block" in str(exc)
    else:
        raise AssertionError("Invalid block range should be rejected")
