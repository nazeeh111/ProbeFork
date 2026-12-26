"""Finite local checks for NAMED.md. This is not a proof of the all-order result."""

from collections import Counter
from itertools import product
from math import comb

from .frontier import solve, word


def matching(a, b, i=0, used=frozenset()):
    if i == len(a):
        yield ()
        return
    for j in [-1] + [j for j, y in enumerate(b) if a[i] == y and j not in used]:
        for tail in matching(a, b, i + 1, used | {j}):
            yield (j, *tail)


def signs():
    report = {}
    for h_a, h_b in product(range(2), repeat=2):
        if h_a == h_b == 1:
            continue
        a = [(1, h_a)] + [(0, 1)] * (2 - h_a) + [(0, 0)] * (1 + h_a)
        b = [(h_b, 1)] + [(1, 0)] * (2 - h_b) + [(0, 0)] * (1 + h_b)
        summary = Counter()
        for links in matching(a, b):
            # Each unlinked full site has a separate auxiliary label.
            for w in (2, 3, 17):
                sites = Counter()
                for k, x in enumerate(a):
                    sites[x, links[k] if links[k] >= 0 else k + 4] += w if k == 0 else 1
                for k, x in enumerate(b):
                    sites[x, k] -= w if k == 0 else 1
                plus = [x for (x, _), v in sites.items() if v > 0]
                minus = [x for (x, _), v in sites.items() if v < 0]
                n = len(plus) + len(minus)
                summary[n] += 1
                assert n >= 4 + h_a + h_b
                if n == 4:
                    for side in (plus, minus):
                        assert len(side) == 2
                        assert {i for i, j in side} == {0, 1}
        report[str((h_a, h_b))] = dict(sorted(summary.items()))
    return report


def coheavy():
    # Both heavy words read 11. With only e changed by global reversal
    # the raw policy i, then e if positive else j, gets 2W+2 at k=1.
    out = []
    for w in (2, 3, 17):
        cases = tuple(
            (v, v ^ 8, m)
            for e in (0, 1)
            for p, m in ((3, w), (0, 1), (4, 1), (1 << (1 - e), 1))
            for v in (p | (e << 3),)
        )
        optimum = solve(cases, 4)[0]
        assert optimum >= 2 * w + 2
        out.append((w, optimum))
    return out


def common_without_named():
    # Omitting the fixed-batch named hypothesis permits a common signed pair.
    out = []
    for w in (2, 3, 17):
        data = []
        for mode in "XA":
            rows = tuple(word(mode, w, False))
            a, b = (Counter() for _ in range(2))
            for x, y, v in rows:
                a[x] += v
                b[y] += v
            a.subtract(b)
            data.append(({k: v for k, v in a.items() if v}, solve(rows, 4)[:3]))
        assert data[0][0] == data[1][0]
        assert data[0][1] == (4, 8, 8)
        assert data[1][1] == (2 * w, 2 * w, 4 * w)
        out.append(w)
    return out


def alternating():
    checked = 0
    for t in range(1, 17):
        for b in range(t):
            for u in range(1, t + 1):
                v = min(b, t - u)
                assert 0 <= b - v < u
                z = sum((-1) ** i * comb(u, i) for i in range(b - v + 1))
                assert z == (-1) ** (b - v) * comb(u - 1, b - v) and z != 0
                checked += 1
    return checked


def main():
    return {
        "signed_site_histograms": signs(),
        "exceptional_raw_optima": coheavy(),
        "counterexample_if_named_removed": common_without_named(),
        "selector_checks": alternating(),
    }
