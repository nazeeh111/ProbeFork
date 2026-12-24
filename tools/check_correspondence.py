"""Check when pairing reveals information that isolated experiments cannot.

Run with python -BS -m tools.check_correspondence [--verilog]. The
enumeration uses only response words. The last step also exercises the
package and external circuit or optical simulations on the same cases.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
import json

# Local anonymous order. The last three readings are source and two alternatives.
COLS = (63, 64, 3, 243, 234, 233, 230)
COUPLINGS = ((1, 0, 2, 3, 4, 5, 6, 7), (0, 1, 3, 2, 4, 5, 6, 7))


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def full(table):
    return tuple(sum(((c >> i) & 1) << j for j, c in enumerate(table)) for i in range(8))


def enumerate_sets(words):
    @cache
    def trees(live, available, b):
        if len(live) == 1:
            return {1 << live[0]}
        ans = {0}
        if not b:
            return ans
        for j in available:
            next_tests = tuple(i for i in available if i != j)
            sets = [
                trees(tuple(i for i in live if (words[i] >> j) & 1 == bit), next_tests, b - 1)
                for bit in (0, 1)
            ]
            ans.update(u | v for u, v in product(*sets))
        return ans

    return sorted(trees(tuple(range(8)), tuple(range(5)), 3))


def isolate(words, t):
    counts = Counter(w & t for w in words)
    return sum(1 << i for i, w in enumerate(words) if counts[w & t] == 1)


def preimage(perm, s):
    return sum(((s >> j) & 1) << i for i, j in enumerate(perm))


def evidence():
    panels = [(*COLS[:4], e) for e in COLS[4:]]
    local = full(panels[0])
    require(len(set(local)) == 8, "not all rows distinct")
    require(len({x & 15 for x in local}) < 8, "no old ties")
    wins = enumerate_sets(local)
    maximal = [x for x in wins if not any(y != x and x & y == x for y in wins)]
    require(len(wins) == 49 and maximal == [31, 79, 215, 221], "unexpected attainable sets")
    matrices = []
    pairs = []
    for pi, panel in zip(COUPLINGS, panels[1:], strict=True):
        other = full(panel)
        require(other == tuple(local[j] for j in pi), "unexpected correspondence")
        for t in range(32):
            require(isolate(local, t) == isolate(other, t), "changed names")
        require(
            set(enumerate_sets(other)) == {preimage(pi, y) for y in wins}, "failed equivariance"
        )
        matrices.append([[(x & preimage(pi, y)).bit_count() for y in maximal] for x in maximal])
        # One paired draw with e, 2 and 3 on both arms is as informative as
        # seeing both complete words, for this two-world decision.
        pairs.append([(x & 28, y & 28) for x, y in zip(local, other, strict=True)])
    values = [
        max((x & preimage(pi, y)).bit_count() for x, y in product(wins, repeat=2))
        for pi in COUPLINGS
    ]
    blind = max(
        sum((x & preimage(pi, y)).bit_count() for pi in COUPLINGS)
        for x, y in product(wins, repeat=2)
    )
    require(values == [6, 6] and blind == 11, "joint upper bounds")
    require(
        [matrices[j][j + 2][j + 2] for j in range(2)] == [6, 6], "no common local rule by world"
    )
    for pattern in (215, 221):
        require(
            sum((pattern & preimage(pi, pattern)).bit_count() for pi in COUPLINGS) == 11,
            "mixture not minimax",
        )
    overlap = set(pairs[0]) & set(pairs[1])
    require(
        all({i for i, x in enumerate(block) if x in overlap} == {4, 5, 6, 7} for block in pairs),
        "three queries not sufficient for an informative pair",
    )
    # Bayes dynamic program over the two likelihood masses. Common observations
    # preserve odds and all other paired observations reveal the world.
    choices = [
        ((x & preimage(COUPLINGS[0], y)).bit_count(), (x & preimage(COUPLINGS[1], y)).bit_count())
        for x, y in product(wins, repeat=2)
    ]

    @cache
    def bayes(a, b, h):
        if h == 0:
            return max(a * x + b * y for x, y in choices)
        return sum(
            bayes(a * pairs[0].count(obs), b * pairs[1].count(obs), h - 1)
            for obs in set(pairs[0] + pairs[1])
        )

    scores = [Fraction(bayes(1, 1, h), 16 * 8**h) for h in range(9)]
    require(
        scores == [Fraction(3, 4) - Fraction(1, 16 * 2**h) for h in range(9)],
        "finite likelihood test",
    )
    return dict(
        columns=COLS,
        worlds=COUPLINGS,
        attainable=wins,
        frontier=maximal,
        joint=matrices,
        each=values,
        blind_sum=blind,
        observations=pairs,
        bayes=list(map(str, scores)),
    )


def devices(d, verilog):
    from probefork import Panel, Table, JointOracle
    from probefork.realize import aperture, circuit, grating
    from tools import verilog_replay, optical_replay

    checked = []
    for make in (aperture, grating, circuit):
        if make is circuit and not verilog:
            continue
        library, options = make(Table(8, COLS))
        batch = []
        for k in range(4, 7):
            panel = Panel.from_dict(
                dict(**library, probes=[*options[:4], options[k]], invert=[0] * 5)
            )
            actual = panel.compile()
            require(actual == Table(8, (*COLS[:4], COLS[k])), "prediction mismatch")
            solver = verilog_replay if make is circuit else optical_replay
            require(
                solver.replay(panel.as_dict()) == [list(x) for x in actual.rows()], "device replay"
            )
            batch.append(actual)
        for j, target in enumerate(batch[1:]):
            oracle = JointOracle(batch[0], target)
            require(set(oracle.left.frontier(3)) == set(d["frontier"]), "frontier mismatch")
            require(oracle.value(3).both == 6, "wrong centralized score")
            # Deploy a *single* local policy on both versions, after
            # reindexing target rows by their local full word.
            policy = oracle.left.policy(3, (215, 221)[j])
            marks = []
            for menu in (batch[0], target):
                won = 0
                for i in range(8):
                    live = 255
                    for b in (3, 2, 1):
                        a = policy.choose(live, b)
                        if a is None:
                            break
                        pred = batch[0].columns[a]
                        live &= pred if menu.read(i, a) else ~pred
                    if live.bit_count() == 1:
                        won |= 1 << i
                marks.append(won)
            require((marks[0] & marks[1]).bit_count() == 6, "policy underachieves")
        checked.append(make.__name__)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verilog", action="store_true")
    a = parser.parse_args()
    d = evidence()
    d["devices"] = devices(d, a.verilog)
    print(json.dumps(d, indent=2))
