"""Post hoc. Can changing dependence alone reverse the variance effect?

For any setting require a partner with the opposite optimal opening. Require
probability q of its XOR2 partner, else its XOR3 partner. Only four assignments
are possible. The two endpoints of the feasible line determine the envelope.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path

from .variance import GROUPS, STEMS, write

ORDER = ("2301", "3210", "2310", "3201")


def probabilities(q, t):
    """Common marginals, P(XOR2 edge) = q for every episode."""
    if not 0 <= t <= min(q, 1 - q):
        raise ValueError("infeasible mixture")
    return q - t, 1 - q - t, t, t


def mix(values, q, t):
    return sum(v * p for v, p in zip(values, probabilities(q, t), strict=True))


def region(values):
    """Open sign-opposition intervals. The curves are piecewise linear."""

    def edge(q, k):
        return mix(values, q, k * min(q, 1 - q))

    points = {0.0, 0.5, 1.0}
    for x, y in ((0.0, 0.5), (0.5, 1.0)):
        for k in (0, 1):
            v, w = edge(x, k), edge(y, k)
            if v * w < 0.0:
                points.add(x - (y - x) * v / (w - v))
    points = sorted(points)
    pairs = []
    for x, y in zip(points, points[1:]):
        mid = (x + y) / 2
        if edge(mid, 0) * edge(mid, 1) < 0:
            if pairs and x == pairs[-1][1] and edge(x, 0) * edge(x, 1) < 0:
                pairs[-1] = (pairs[-1][0], y)
            else:
                pairs.append((x, y))
    return pairs


def compute(root):
    groups = defaultdict(dict)
    with (root / "permutation.csv").open(encoding="utf-8") as stream:
        rows = list(DictReader(stream))
    if len(rows) != len(GROUPS) * len(STEMS) * 9:
        raise ValueError("incomplete permutations")
    for r in rows:
        if r["permutation"] in ORDER:
            key = r["policy"], int(r["seed"])
            if key[0] not in GROUPS or key[1] not in STEMS or r["permutation"] in groups[key]:
                raise ValueError("incorrect assignment ledger")
            groups[key][r["permutation"]] = r
    if len(groups) != len(GROUPS) * len(STEMS):
        raise ValueError("missing models")
    results = []
    for (policy, seed), data in groups.items():
        if set(data) != set(ORDER):
            raise ValueError("missing disjoint pairing")

        def values(key):
            return [float(data[x][key]) for x in ORDER]

        base = values("a")
        if min(base) <= 0 or len(set(base)) != 1:
            raise ValueError("different gradient populations")
        v = values("relative_change")
        effect = region(v)
        q = 0.75
        for key in ("reward", "joint", "b", "diagonal"):
            if abs(mix(values(key), q, 0) - mix(values(key), q, 0.25)) > 1e-10:
                raise ValueError("changed directed-edge statistics")
        results.append(
            dict(
                policy=policy,
                seed=seed,
                lo=" ".join(f"{x:.12g}" for x, _ in effect),
                hi=" ".join(f"{y:.12g}" for _, y in effect),
                components=len(effect),
                baseline=base[0],
                reciprocal=mix(v, q, 0),
                directed=mix(v, q, 0.25),
                joint=mix(values("joint"), q, 0),
            )
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    results = compute(root)
    write(results, root / "marginals.csv")
    print("Mapped", len(results), "cases")
    for row in results:
        if row["components"]:
            print(row)
