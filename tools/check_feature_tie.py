"""Integer audit of the selector obstruction and its parity lifts.

Run with python -B -S -m tools.check_feature_tie. For a cross-check with
Icarus Verilog, pass --verilog.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations, product
import json
from math import comb

from probefork import Oracle, Selector, Table
from probefork.realize import construction, realize


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(mask):
    return [w for w in range(32) if mask >> w & 1]


def branch(words, m):
    """Exact statistics for one branch, with distinct complete rows."""
    w = len(words)
    full = (1 << w) - 1
    columns = [sum(((word >> j) & 1) << i for i, word in enumerate(words)) for j in range(m)]
    cuts = [min(c, c ^ full) for c in columns if c not in (0, full)]
    counts = sorted(min(c.bit_count(), w - c.bit_count()) for c in cuts)
    mins = sorted(min((c if c >> i & 1 else c ^ full).bit_count() for c in cuts) for i in range(w))
    distances = Counter((a ^ b).bit_count() for a, b in combinations(words, 2))
    closest = sorted(min((a ^ b).bit_count() for b in words if b != a) for a in words)
    return (w, counts, len(set(cuts)), sorted(distances.items()), closest, mins)


def descriptor(words, m):
    return [[branch([a for a in words if a >> j & 1 == b], m) for b in range(2)] for j in range(m)]


def parity_family(support, t, offset):
    return sorted(
        (a & 15) | (z << 4)
        for a in support
        for z in range(1 << t)
        if (z.bit_count() ^ offset) & 1 == a >> 4
    )


def seed_statistics(a, j, b):
    selected = [w for w in a if w >> j & 1 == b]
    hist = Counter((((u ^ v) & 15).bit_count(), (u ^ v) >> 4) for u, v in combinations(selected, 2))
    old_counts = sorted(sum(v >> i & 1 for v in selected) for i in range(4) if i != j)
    old_mins = sorted(
        min(sum((u ^ v) >> i & 1 == 0 for v in selected) for i in range(4) if i != j)
        for u in selected
    )
    return dict(
        w=len(selected),
        old_counts=old_counts,
        old_mins=old_mins,
        changed_ones=sum(v >> 4 for v in selected),
        pairs=[list(k) + [v] for k, v in sorted(hist.items())],
        minimums=branch(selected, 5)[-1],
        nearest=branch(selected, 5)[-2],
    )


def predicted(record, t):
    """Lift statistics using binomial coefficients, without materializing new words."""
    copies = 1 << (t - 1)
    w = record["w"]
    counts = [copies * min(c, w - c) for c in record["old_counts"]]
    hist = Counter()
    for r, d, n in record["pairs"]:
        for i in range(d, t + 1, 2):
            hist[r + i] += n * copies * comb(t, i)
    for i in range(2, t + 1, 2):
        hist[i] += w * copies * comb(t, i) // 2
    if t == 1:
        e = record["changed_ones"]
        counts.append(min(e, w - e))
        mins = record["minimums"]
    else:
        counts.extend([copies * w // 2] * t)
        mins = sorted([min(c * copies, w * copies // 2) for c in record["old_mins"]] * copies)
    return (
        w * copies,
        sorted(counts),
        3 + t,
        sorted(hist.items()),
        sorted(record["nearest"] * copies),
        mins,
    )


def check(through=5, *, verilog=False):
    if not 1 <= through <= 7:
        raise ValueError("use 1–7 free shares for this quadratic check")
    a, b = rows(6756122), rows(5969702)

    def swap(i):
        return i ^ 6 if ((i >> 1) ^ (i >> 2)) & 1 else i

    require(sorted(map(swap, a)) == b, "support permutation failed")
    for mask in range(32):
        ca, cb = (Counter(x & mask for x in side) for side in (a, b))
        require(sorted(ca.values()) == sorted(cb.values()), "profile")
        require(mask.bit_count() > 2 or ca == cb, "low-order labeled law")
    base = [seed_statistics(a, 1, bit) for bit in range(2)]
    require(base == [seed_statistics(a, 2, bit) for bit in range(2)], "different seed slices")
    comparisons = 0
    for t, offset in product(range(1, through + 1), (0, 1)):
        aa, bb = (parity_family(s, t, offset) for s in (a, b))
        left = descriptor(aa, 4 + t)
        right = descriptor(bb, 4 + t)
        require(left == right, "integer feature descriptors differ")
        require(left[1] == [predicted(v, t) for v in base], "incorrect lift formula")
        comparisons += 2 * (4 + t)
    direct = []
    for order in (2, 3):
        joint = construction("feature-tie", order)
        tabs = [Table(joint.n, (*joint.columns[:-3], col)) for col in joint.columns[-3:-1]]
        vectors = [
            [Selector(tab).features(tab.full, order + 1, j) for j in range(tab.m)] for tab in tabs
        ]
        require(vectors[0] == vectors[1], "deployed input discrepancy")
        if order == 2:
            direct = [[v.solved for v in Oracle(t).q(3)] for t in tabs]
            require(direct == [[5, 6, 5, 4, 5], [5, 5, 6, 4, 5]], "wrong forced scores")
        for device in ("aperture", "grating", "circuit"):
            family = realize(joint, device)
            if device != "circuit":
                from tools.optical_replay import replay

                words = [replay(panel.as_dict()) for panel in (family.left, family.right)]
            elif verilog:
                from tools.verilog_replay import replay_family

                all_rows = replay_family(family.as_dict())
                words = [all_rows[k] for k in ("left", "right")]
            else:
                continue
            require(
                words == [[list(r) for r in tab.rows()] for tab in tabs],
                "independent instrument mismatch",
            )
    return dict(
        masks=[6756122, 5969702],
        forced=direct,
        slices=base,
        shares_through=through,
        branch_checks=comparisons,
        verilog=verilog,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, default=5)
    parser.add_argument("--verilog", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.through, verilog=args.verilog), indent=2))
