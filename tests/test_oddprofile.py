"""Odd-population reconstruction, including malformed and even controls."""

from collections import Counter
from random import Random

import pytest

from probefork import Oracle
from probefork.realize import seed
from tools.oddprofile import moments, recover


def _direct(words, width):
    return tuple(
        sum(v**2 for v in Counter(w & mask for w in words).values())
        for mask in range(1 << width)
    )


@pytest.mark.parametrize("width", [0, 1, 3, 6, 9])
def test_odd_multiplicities_and_unknown_polarities(width):
    rng = Random(77 + width)
    data = [rng.randrange(1 << width) for _ in range(73)]
    histogram = Counter(data)
    counts = tuple(histogram[i] for i in range(1 << width))
    direct = _direct(data, width)
    ones = [sum(w >> j & 1 for w in data) for j in range(width)]
    orientation = sum((2 * v > len(data)) << j for j, v in enumerate(ones))
    assert moments(counts) == direct
    assert recover(direct, ones) == counts
    assert recover(direct) == tuple(counts[i ^ orientation] for i in range(1 << width))
    # Independent relabelings leave every unpolarized summary alone.
    flip = rng.randrange(1 << width)
    assert moments([counts[i ^ flip] for i in range(len(counts))]) == direct


def test_arbitrary_precision_counts():
    scale = (1 << 103) + 17
    counts = (2 * scale, scale, 0, 2 * scale)
    summary = tuple(scale**2 * x for x in (25, 13, 13, 9))
    assert moments(counts) == summary
    assert recover(summary, [3 * scale, 2 * scale]) == counts
    assert recover(summary) == (scale, 2 * scale, 2 * scale, 0)


@pytest.mark.parametrize(
    "data, labels, issue",
    [
        ([], None, "whole cube"),
        ([9, 5, 3], None, "whole cube"),
        ([9, True], None, "whole cube"),
        ([9, -5], None, "whole cube"),
        ([9, 5.0], None, "whole cube"),
        ([0], None, "odd population"),
        ([3], None, "odd population"),
        ([4], None, "odd population"),
        ([9, 3], None, "second moments"),
        ([9, 6], None, "second moments"),
        ([9, 5, 5, 9], None, "no nonnegative integer"),
        ([9, 5], [], "per coordinate"),
        ([9, 5], [True], "per coordinate"),
        ([9, 5], [4], "per coordinate"),
        ([9, 5], [0], "inconsistent"),
    ],
)
def test_reject_impossible_observations(data, labels, issue):
    with pytest.raises(ValueError, match=issue):
        recover(data, labels)


def test_same_even_moments_different_three_purchase_counts():
    pair = seed("different-starts")
    words = [
        [sum(bit << i for i, bit in enumerate(row)) for row in table.rows()]
        for table in pair
    ]
    summary = _direct(words[0], 7)
    assert _direct(words[1], 7) == summary
    assert summary[0] == 38**2
    assert [Oracle(t).value(3).solved for t in pair] == [3, 4]
    with pytest.raises(ValueError, match="odd population"):
        recover(summary)
