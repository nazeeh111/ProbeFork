"""The local-score obstruction and the one-bit policy use no fitted model."""

from dataclasses import replace
from itertools import combinations

import pytest

from probefork import Oracle, Table
from tools.incidencescope import choose, clue, describe, play, score
from tools.incidencescope.__main__ import check_prefixes, tables, unmarked


def test_relative_order_of_the_only_two_optimal_openings():
    left, right = tables(2)
    views = [describe(t, t.full) for t in (left, right)]
    a, b = views
    assert [j for j in range(7) if a[j] != b[j]] == [0, 1, 2, 3, 5]
    assert [j for j in range(7) if unmarked(a[j]) != unmarked(b[j])] == [3, 5]
    assert [clue(x) for x in views] == [13, 12]
    q = [[v.solved for v in Oracle(t).q(3)] for t in (left, right)]
    assert q == [[2, 2, 2, 2, 3, 2, 2], [2, 2, 2, 2, 3, 2, 4]]
    assert [choose(x, x.full, 3, context=True) for x in (left, right)] == [4, 6]
    assert [play(x, 3, context=False) for x in (left, right)] == [3, 3]
    assert [play(x, 3, context=True) for x in (left, right)] == [3, 4]


def test_raw_message_error_and_unknown_input_rejections():
    panel, _ = tables(2)
    with pytest.raises(ValueError, match="invalid population"):
        describe(panel, 0)
    views = list(describe(panel, panel.full))
    with pytest.raises(ValueError, match="qualifying outcome"):
        clue(views + [views[3]])
    pos, neg = views[3]
    new = tuple(tuple((d, 8 if c == 10 else c) for d, c in row) for row in pos.records)
    views[3] = (replace(pos, records=new), neg)
    with pytest.raises(ValueError, match="signal"):
        clue(views)
    with pytest.raises(ValueError):
        play(Table(2, (0,)), 1, context=False)


def test_local_operator_finishes_every_small_distinct_subset():
    for size in range(2, 9):
        for rows in combinations(range(8), size):
            menu = Table(size, tuple(
                sum(((row >> j) & 1) << i for i, row in enumerate(rows)) for j in range(3)
            ))
            oracle = Oracle(menu)
            views = describe(menu, menu.full)
            for b in (1, 2):
                q = oracle.q(b)
                for j in menu.splitters(menu.full):
                    assert score(views[j], b) == q[j].solved
                assert play(menu, b, context=False) == oracle.value(b).solved


def test_all_prefixes_with_three_shares():
    assert check_prefixes(4) == dict(
        k=4,
        n=152,
        early=7,
        last_share=12,
        pointwise=[12, 12],
        contextual=[12, 16],
    )
