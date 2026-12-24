"""Reconstruct the bounds on the price of conclusive evidence.

Every scalar pair is (number conclusive under the true model, total signed
return under the specified fixed reader). There is no discounting. Tests
and reports may terminate the experiment before the budget runs out.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from functools import cache
from itertools import combinations
import json

from probefork import Observation, Panel, Table, training_credit
from probefork.realize import circuit


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def words(rows, width):
    cols = tuple(sum(((w >> j) & 1) << i for i, w in enumerate(rows)) for j in range(width))
    return Table(len(rows), cols)


def arbitrary(n):
    """A history-sensitive adversarial report. Be accurate only on one opening."""
    if n < 2:
        raise ValueError("require competing hypotheses")
    if n == 2:
        return words([0, 1], 1), 1, None
    if n == 3:
        return words([0, 1, 2], 2), 1, None
    if n == 4:
        return words([0, 0, 1, 3], 2), 1, 1
    return words([0] * (n - 4) + [1, 2, 5, 9], 4), 2, 1


def shielded(b, extra=0):
    """Tie-only failure with a sharp budget threshold, including at budgets 2, 3, 4.

    Each row of the large class needs all left-hand tests. Force each left-hand
    neighbor to require at least b+1 purchases by placing a full b-dimensional
    cube there. The remaining singletons need every right-hand test.
    """
    if b < 2 or extra < 0:
        raise ValueError("expected b>=2, extra>=0")
    m = 1 << b
    rows = [0] * m
    for i in range(b):
        rows.extend((1 << i) | (pad << (2 * b)) for pad in range(m))
    rows.extend((m - 1) | (word << b) for word in range(1, m))
    rows.extend([m - 1] * extra)
    return words(rows, 3 * b)


def compact(b, extra=0):
    """Budget-tight tie-only bound with every row contributing, at b >= 5."""
    if b < 5 or extra < 0:
        raise ValueError("expected b>=5, extra>=0")
    m = 1 << b
    rows = [0] * (m - b * (b + 1))
    for k in (1, 2):
        for js in combinations(range(b), k):
            rows.extend([sum(1 << j for j in js)] * 2)
    rows.extend((m - 1) | (word << b) for word in range(1, m))
    rows.extend([m - 1] * extra)
    return words(rows, 2 * b)


def frontier(t, budget, *, honest=None, tie_only=True):
    """Maximal signed score at every attainable number of conclusive rows.

    All continuations after a prescribed first purchase share the same
    report behavior. Later non-splitting purchases can therefore be omitted.
    """

    @cache
    def visit(live, h, valid):
        size = live.bit_count()
        probes = t.splitters(live)
        if not probes:
            return {size: size if valid and (not tie_only or size == 1) else -size}
        wins = {0: 0 if valid else -size}
        if h:
            for j in probes:
                side = live & t.columns[j]
                branch = visit(side, h - 1, valid)
                other = visit(live ^ side, h - 1, valid)
                for i, x in branch.items():
                    for k, y in other.items():
                        wins[i + k] = max(wins.get(i + k, -size), x + y)
        return wins

    if tie_only:
        return visit(t.full, budget, True)
    # Allow stopping before the first purchase, and any first test.
    require(t.splitters(t.full), "require a nonpure root")
    wins = {0: 0 if honest is None else -t.n}
    for j, c in enumerate(t.columns):
        require(c and c != t.full, "non-split first test")
        for i, x in visit(c, budget - 1, j == honest).items():
            for k, y in visit(t.full ^ c, budget - 1, j == honest).items():
                wins[i + k] = max(wins.get(i + k, -t.n), x + y)
    return wins


def threshold(front):
    best = max(front)
    return max(
        Fraction(r - front[best], best - count) for count, r in front.items() if count != best
    )


def reader_paths(t, b, reader, *, verilog=False):
    """Score the two extremal fixed schedules using the actual learned reader."""
    spec, probes = circuit(t)
    panel = Panel.from_dict(dict(**spec, probes=probes, invert=[0] * t.m))
    require(panel.compile() == t, "circuit error")
    if verilog:
        from tools.verilog_replay import replay

        require(replay(panel.as_dict()) == [list(r) for r in t.rows()], "RTL error")
    pairs = []
    for offset in (0, b):
        conclusive = score = utility = 0
        for i in range(t.n):
            h = tuple((j, panel.read(i, j)) for j in range(offset, offset + b))
            claim = reader(Observation(t, h, 0))
            x = training_credit(t, h, claim, budget=b)
            conclusive += x.conclusive
            score += x.reward
            utility += x.utility
        pairs.append(
            dict(
                tests=list(range(offset, offset + b)),
                evidence=conclusive,
                score=score,
                utility=utility,
            )
        )
    m = 1 << b
    require(
        [(p["evidence"], p["score"]) for p in pairs] == [(m, -m), (m - 1, m - 1)],
        "reader did not exhibit the stated error",
    )
    return pairs


def audit(*, verilog=False):
    from tools.joint.portable import JointPolicy

    reader = JointPolicy.released(101, "count")
    rows = []
    for n in range(2, 65):
        t, b, first = arbitrary(n)
        s = frontier(t, b, honest=first, tie_only=False)
        require(threshold(s) == 2 * n - 3, "arbitrary reporter threshold")
        rows.append(dict(reader="adversarial", n=n, b=b, frontier=s, threshold=2 * n - 3))
    for name, build, starts in (
        ("shielded", shielded, range(2, 5)),
        ("compact", compact, range(5, 9)),
    ):
        for b in starts:
            for extra in (0, 1, 3):
                t = build(b, extra)
                f = frontier(t, b)
                m = 1 << b
                require(
                    max(f) == m
                    and f[m] == -m
                    and f[m - 1] == m - 1
                    and max(f.values()) == m - 1
                    and threshold(f) == 2 * m - 1,
                    "tie reporter threshold",
                )
                row = dict(
                    reader="miss_ties",
                    construction=name,
                    n=t.n,
                    b=b,
                    threshold=2 * m - 1,
                    frontier=f,
                )
                if b <= 4 and extra == 0:
                    row.update(
                        count_101=reader_paths(t, b, reader, verilog=verilog), verilog=verilog
                    )
                rows.append(row)
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verilog", action="store_true")
    audit(**vars(p.parse_args()))
