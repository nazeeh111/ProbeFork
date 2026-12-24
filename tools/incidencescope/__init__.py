"""Pointwise and contextual policies for the seven-test separation and its parity lifts.

Both rules see only the public live response table. The contextual rule
broadcasts one bit to all test scores when three measurements remain.
Neither rule is a fitted policy or a general-purpose optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass

from probefork.core import indices


@dataclass(frozen=True)
class Side:
    # One sorted, anonymous list per member of this outcome. Each token
    # counts the chosen outcome of one test among all live rows, then within
    # this side. The order of tokens and member records is discarded.
    records: tuple[tuple[tuple[int, int], ...], ...]

    @property
    def n(self):
        return len(self.records)

    def contains(self, k):
        return any(c == k for record in self.records for _, c in record)

    def cross(self, a, b):
        """Sum H_a H_b, where H_c counts tokens of local size c."""
        return sum(
            sum(c == a for _, c in record) * sum(c == b for _, c in record)
            for record in self.records
        )


def describe(table, live):
    if type(live) is not int or not 0 < live <= table.full:
        raise ValueError("invalid population mask")
    yes = tuple(c & live for c in table.columns)
    negative = tuple(c ^ live for c in yes)
    tokens = {
        r: tuple(v if v >> r & 1 else v ^ live for v in yes)
        for r in indices(live)
    }
    sides = {}
    for u in (*yes, *negative):
        sizes = {v: (v.bit_count(), (v & u).bit_count()) for v in (*yes, *negative)}
        sides[u] = Side(tuple(sorted(
            tuple(sorted(sizes[v] for v in tokens[r])) for r in indices(u)
        )))
    return tuple((sides[u], sides[u ^ live]) for u in yes)


def clue(descriptions):
    options = [
        side for test in descriptions for side in test
        if side.n == 21 and side.contains(18)
    ]
    if len(options) != 1:
        raise ValueError("expected exactly one qualifying outcome in this family")
    count = options[0].cross(10, 14)
    if count not in (12, 13):
        raise ValueError("unrecognized signal")
    return count


def score(sides, remaining, signal=False):
    """Per-test scores. The last two steps apply to any distinct binary words."""
    if remaining > 3:
        return min(side.n for side in sides)
    if remaining == 3:
        small = min(sides, key=lambda side: side.n)
        return int(small.n == 18 and small.contains(15) if signal else small.n == 10)
    if remaining == 2:
        return sum(side.n if side.n <= 2 else int(side.contains(1)) for side in sides)
    if remaining == 1:
        return sum(side.n == 1 for side in sides)
    raise ValueError("expected a positive budget")


def choose(table, live, remaining, *, context):
    views = describe(table, live)
    choices = [j for j, sides in enumerate(views) if all(u.n for u in sides)]
    if not choices:
        return None
    signal = context and remaining == 3 and clue(views) == 12
    return max(choices, key=lambda j: score(views[j], remaining, signal))


def play(table, budget, *, context, live=None):
    """Execute once down every branch and integrate over the truth."""
    if live is None:
        live = table.full
    if live.bit_count() == 1:
        return 1
    if not budget:
        return 0
    j = choose(table, live, budget, context=context)
    if j is None:
        raise ValueError("distinct complete words are required")
    left = table.columns[j] & live
    return sum(
        play(table, budget - 1, context=context, live=rows) for rows in (left, left ^ live)
    )
