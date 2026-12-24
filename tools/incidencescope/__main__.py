"""Check the scoring bound, all partial share outcomes, and both explicit policies."""

import argparse
from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path
from random import Random

from probefork import Oracle, Table
from probefork.realize import construction, realize

from . import choose, clue, describe, play


def check(test, error):
    if not test:
        raise ValueError(error)


def tables(k):
    design = construction("different-starts", order=k)
    return tuple(Table(design.n, (*design.columns[:-3], c)) for c in design.columns[-3:-1])


def pairs(table, live):
    cols = [c & live for c in table.columns]
    return [(a & b).bit_count() for a in cols for b in cols]


def margins(table):
    old = table.columns[:-1]
    e = table.columns[-1]
    return Counter(
        (
            tuple(sorted((c if c >> r & 1 else table.full ^ c).bit_count() for c in old)),
            (e >> r) & 1,
        )
        for r in range(table.n)
    )


def unmarked(sides):
    """Remove the token giving the size of an outcome in the full live set."""
    return tuple(
        Counter(tuple(sorted(c for _, c in row)) for row in side.records)
        for side in sides
    )


def check_prefixes(k):
    a, b = tables(k)
    t = k - 2
    shares = range(6, a.m)
    early = final = 0
    for values in product((-1, 0, 1), repeat=t + 1):
        prefix = tuple((j, v) for j, v in zip(shares, values, strict=True) if v != -1)
        if len(prefix) > t:
            continue
        states = (a.survivors(prefix), b.survivors(prefix))
        check(all(s.bit_count() == a.n >> len(prefix) for s in states), "partial mass")
        ia, ib = (describe(x, s) for x, s in zip((a, b), states, strict=True))
        check(pairs(a, states[0]) == pairs(b, states[1]), "pair law")
        changed = {j for j in range(a.m) if ia[j] != ib[j]}
        if len(prefix) < t:
            check(not changed, "early signal")
            early += 1
        else:
            last = next(j for j, v in zip(shares, values, strict=True) if v == -1)
            check(changed == {0, 1, 2, 3, 5}, "wrong altered branch summaries")
            plain = {j for j in changed if unmarked(ia[j]) != unmarked(ib[j])}
            check(plain == {3, 5}, "wrong unmarked summaries")
            check((clue(ia), clue(ib)) == (13, 12), "context signal")
            for x, s, expected in zip((a, b), states, (4, last), strict=True):
                check(choose(x, s, 3, context=True) == expected, "wrong contextual choice")
                check(choose(x, s, 3, context=False) == 4, "wrong fixed choice")
            final += 1
    check(early + final == 3 ** (t + 1) - 2 ** (t + 1), "incomplete partial histories")
    local = [play(x, k + 1, context=False) for x in (a, b)]
    global_scores = [play(x, k + 1, context=True) for x in (a, b)]
    check(local == [3 << t, 3 << t], "pointwise policy")
    check(global_scores == [3 << t, 4 << t], "contextual policy")
    return dict(
        k=k, n=a.n, early=early, last_share=final, pointwise=local, contextual=global_scores,
    )


def permuted(table, rng):
    row_order = list(range(table.n))
    column_order = list(range(table.m))
    rng.shuffle(row_order)
    rng.shuffle(column_order)
    cols = []
    for j in column_order:
        polarity = rng.randrange(2)
        cols.append(sum((table.read(r, j) ^ polarity) << i for i, r in enumerate(row_order)))
    return Table(table.n, tuple(cols))


def run():
    a, b = tables(2)
    for device in ("aperture", "circuit", "grating"):
        pair = realize(construction("different-starts"), device)
        check((pair.left.compile(), pair.right.compile()) == (a, b), device)
    check(margins(a) == margins(b), "two-free-share records")
    q = [[v.solved for v in Oracle(t).q(3)] for t in (a, b)]
    check(q == [[2, 2, 2, 2, 3, 2, 2], [2, 2, 2, 2, 3, 2, 4]], "forced counts")
    # Even if all other ranks are chosen separately for the two menus,
    # fixing just the relative ranking of 4 and 6 costs one success.
    prior = {}
    for priority in permutations(range(7)):
        key = priority.index(4) < priority.index(6)
        winners = prior.setdefault(key, set())
        winners.add(priority[0])
    upper = [
        sum(max(values[j] for j in choices) for values in q)
        for choices in prior.values()
    ]
    check(upper == [6, 6], "ranking ceiling")
    rng = Random(87111)
    for _ in range(24):
        for t, expected in [(a, 3), (b, 4)]:
            x = permuted(t, rng)
            check(play(x, 3, context=True) == expected, "context after relabeling")
            check(play(x, 3, context=False) == 3, "pointwise after relabeling")
    return dict(
        forced=q, upper=upper, products=[clue(describe(x, x.full)) for x in (a, b)],
        distinct_margin_records=len(margins(a)), relabeled_menus=48,
        partial=[check_prefixes(k) for k in range(2, 6)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="show the recomputed data only")
    options = parser.parse_args()
    report = json.dumps(run(), sort_keys=True, indent=2) + "\n"
    if not options.print:
        check(report == Path(__file__).with_name("checked.json").read_text(), "stale counts")
    print(report, end="")
