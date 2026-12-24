"""Concrete full conflicts with a verified failure pattern of a learned reader.

All statements are conditional on the learned reader. The acquisition
selector is optimized anew, and held-out frequencies are a separate check.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from probefork import Observation, Panel, Table, verify
from probefork.realize import circuit

from .evaluate import traverse
from .incentives import optimize
from .portable import JointPolicy
from .study import emit, json_text, require


def singleton_reader(weights):
    """Sufficient exact checks for every eligible candidate count and size.

    I always beats A. At s=1 it beats U. At s>=2, U with minority one
    beats I, and positive slope makes every split preferable to every tie.
    """
    a, b, c, d, e, f, g = map(Fraction, weights["verdict"])
    values = weights["membership"]
    return (
        values[0] >= 0
        and max(values[1:]) < 0
        and a >= c
        and a + b > c + d
        and a + b > e + f
        and g > 0
        and e + g >= a
        and 2 * (e + g) + f > 2 * a + b
    )


def tabulate(words, width):
    return Table(
        len(words),
        tuple(sum(((w >> j) & 1) << i for i, w in enumerate(words)) for j in range(width)),
    )


def parity(b):
    """One row per even word, two per odd word and two indicator tests."""
    rows = []
    for v in range(1 << b):
        code = v | ((v == 1) << b) | ((v == 2) << (b + 1))
        rows.extend([code] * (1 + v.bit_count() % 2))
    return tabulate(rows, b + 2)


def splitting(mass):
    """Every test in both named two-step strategies is informative."""
    rows = [3] + [1] * mass + [2] * mass + [(i << 2) for i in range(1, 8)]
    return tabulate(rows, 5)


def get_score(table, history, reader):
    size = table.survivors(history).bit_count()
    claim = reader(Observation(table, history, 0))
    accepted = verify(table, history, claim, budget=len(history))
    ideal = not table.splitters(table.survivors(history))
    return (
        size * ideal,
        size * (accepted and claim.verdict != "unresolved"),
        size * (not accepted),
    )


def attainable(t, h, reader, splitters_only=False):
    """All (available, positive, invalid) triples reachable by deterministic trees."""

    @cache
    def tree(history):
        if len(history) == h:
            return {get_score(t, history, reader)}
        live = t.survivors(history)
        old = dict(history)
        out = set()
        for j in range(t.m):
            if j in old or (splitters_only and j not in t.splitters(live)):
                continue
            branch = live & t.columns[j]
            children = [
                tree(tuple(sorted((*history, (j, b)))))
                for b, x in enumerate((live ^ branch, branch))
                if x
            ]
            for parts in product(*children):
                out.add(tuple(map(sum, zip(*parts, strict=True))))
        return out

    return sorted(tree(()))


def strategy(panel, t, reader, h, rule):
    cases = {}
    for row in range(t.n):
        history = ()
        for i in range(h):
            j = rule(i, history)
            active = j in t.splitters(t.survivors(history))
            cases[history] = (j, active)
            y = panel.read(row, j)
            require(y == t.read(row, j), "executed fault disagrees with table")
            history += ((j, y),)
        cases[history] = get_score(t, history, reader)
    total = tuple(map(sum, zip(*(v for k, v in cases.items() if len(k) == h), strict=True)))
    return dict(
        total=total,
        all_splitting=all(v[1] for k, v in cases.items() if len(k) < h),
        branches=[
            dict(history=history, test=value[0])
            for history, value in cases.items()
            if len(history) < h
        ],
    )


def inspect(t, reader, h, strong, weak, *, verilog=False, all_splitting=False):
    device, probes = circuit(t)
    panel = Panel.from_dict(dict(**device, probes=probes, invert=[0] * t.m))
    require(panel.compile() == t, "circuit realization")
    if verilog:
        from tools.verilog_replay import replay

        require(replay(panel.as_dict()) == [list(w) for w in t.rows()], "failed independent replay")
    require(
        len({min(c, c ^ t.full) for c in t.columns}) == t.m and len(t.splitters(t.full)) == t.m,
        "vacuous initial test",
    )
    trials = attainable(t, h, reader)
    target = strategy(panel, t, reader, h, strong)
    opening = strategy(panel, t, reader, h, weak)
    size, earned, cost = target["total"]
    require(opening["total"] == (0, 0, 0), "safe strategy failed")
    require(
        size == max(x[0] for x in trials) and earned == max(x[1] for x in trials),
        "covered rate or positive count suboptimal",
    )
    require(
        {x for x in trials if x[1] - x[2] >= 0} == {(0, 0, 0)}, "reward ties at a positive count"
    )
    exact = optimize(t.n, np.asarray([t.columns], np.uint32), [reader], h)[0, 0]
    require(
        exact.tolist() == [[size, earned - cost], [0, 0], [size, earned], [earned, size]],
        "independent optima differ",
    )
    deployed = traverse(t, reader, h)
    extra = {}
    if all_splitting:
        cut = attainable(t, h, reader, True)
        require(
            target["all_splitting"]
            and opening["all_splitting"]
            and (0, 0, 0) in cut
            and target["total"] in cut,
            "constructed strategies should only use nonconstant cuts",
        )
        extra["always_informative"] = cut
    return dict(
        rows=t.n,
        tests=t.m,
        budget=h,
        verilog=verilog,
        panel=panel.as_dict(),
        outputs=trials,
        diagnostic=target,
        avoidance=opening,
        deployed_reward=sum(x[-1] for x in deployed),
        deployed_positive=sum(x[-1] > 0 for x in deployed),
        **extra,
    )


def examples(root, verilog):
    saved = json.loads((root / "deploy/101.json").read_text())["count"]
    require(singleton_reader(saved["params"]), "different reader behavior")
    reader = JointPolicy(saved)
    result = {}
    for b in (3, 4):

        def bypass(i, history, h=b):
            if i == 1:
                return h + history[0][1]
            return max(0, i - 1)

        proof = inspect(parity(b), reader, b, lambda i, h: i, bypass, verilog=verilog)
        require(
            proof["diagnostic"]["total"] == (3 * (1 << (b - 1)), 1 << (b - 1), 1 << b),
            "parity construction",
        )
        require(all(cost >= 2 * p for _, p, cost in proof["outputs"]), "companion injection")
        result[f"parity{b}"] = proof
    for copies in (2, 4, 8):
        proof = inspect(
            splitting(copies),
            reader,
            2,
            lambda i, h: i,
            lambda i, h: i + 2,
            verilog=verilog,
            all_splitting=True,
        )
        require(
            proof["diagnostic"]["total"] == (1 + 2 * copies, 1, 2 * copies)
            and min(x[2] for x in proof["outputs"] if x[1]) == copies,
            "wrong conflict threshold",
        )
        result[f"informative{copies}"] = proof
    if verilog:
        emit(root / "conflict/penalties.json", json_text(result))
    for name, case in result.items():
        print(name, case["outputs"], "deployed", case["deployed_positive"], case["deployed_reward"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verilog", action="store_true")
    a = p.parse_args()
    examples(a.folder, a.verilog)
