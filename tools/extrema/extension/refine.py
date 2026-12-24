"""Check strict refinement, labeled laws, and indexed cell sizes for a pair."""

from collections import Counter


def counts(words, subset):
    return Counter(x & subset for x in words)


def verify(q, a, b, changed):
    """The budget is q. The one changed coordinate is a one-bit mask."""
    width = q + 2
    assert changed.bit_count() == 1 and 0 < changed < 1 << width
    old = ((1 << width) - 1) ^ changed
    assert len(set(a)) == len(set(b)) == len(a) == len(b)
    assert all(0 <= word < 1 << width for arm in (a, b) for word in arm)
    assert counts(a, old) == counts(b, old)
    assert len(counts(a, old)) < len(a)
    for subset in range(1 << width):
        x, y = counts(a, subset), counts(b, subset)
        if subset.bit_count() < q:
            assert x == y, ("labeled law", subset)
        assert sorted(x.values()) == sorted(y.values()), ("profile", subset)
