"""Check the named cases from the device, the complete table and all four constraints.

The family generator has no role in the separate exhaustive enumeration in
tools/rowcheck. This script connects that argument to the executable devices.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import cache
from itertools import combinations
import json

from probefork import Oracle, Table, check_coverage, coverage_proof, indices
from probefork.realize import IDENTITIES, construction, realize
from . import optical_replay, verilog_replay


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def winning_sets(t, budget):
    """Every possible set of certified truths, including voluntary early stops."""

    @cache
    def visit(mask, b):
        if not t.splitters(mask):
            return frozenset([mask])
        ans = {0}
        if b:
            for j in t.splitters(mask):
                side = mask & t.columns[j]
                ans.update(u | v for u in visit(side, b - 1) for v in visit(mask ^ side, b - 1))
        return frozenset(ans)

    return sorted(visit(t.full, budget))


def subset_tests(a, b, order):
    """Compare named singleton sets separately from profiles and word counts."""
    encoded = [
        tuple(sum(bit << j for j, bit in enumerate(row)) for row in t.rows()) for t in (a, b)
    ]
    counts = Counter()
    triples = []
    for subset in range(1 << a.m):
        u, v = [tuple(w & subset for w in side) for side in encoded]
        x, y = Counter(u), Counter(v)
        counts[subset.bit_count()] += 1
        require(sorted(x.values()) == sorted(y.values()), "profile")
        require([x[w] == 1 for w in u] == [y[w] == 1 for w in v], "named certificate set")
        if subset.bit_count() <= order:
            require(x == y, "low-order law")
        if subset.bit_count() == order + 1 and x != y:
            triples.append(indices(subset))
    return dict(subsets=counts.total(), changed_next_laws=triples)


def geometry(a, b):
    """The status of every mixed old projection and its two doubletons."""
    old = Table(a.n, a.columns[:-1])
    require(old.columns == b.columns[:-1] and len(old.blocks) < a.n, "no strict upgrade")
    require(len(a.blocks) == len(b.blocks) == a.n, "nonunique word")
    flag = a.columns[-1] ^ b.columns[-1]
    doubles = [0, 0]
    for block in old.blocks:
        bit = int((block & flag) != 0)
        require((block & flag) == block * bit, "inconsistent class color")
        if block.bit_count() == 2:
            doubles[bit] |= block
    mixed = 0
    for n in range(old.m + 1):
        for js in combinations(range(old.m), n):
            projection = Table(old.n, tuple(old.columns[j] for j in js))
            for cell in projection.blocks:
                if cell & flag and cell & ~flag:
                    mixed += 1
                    require(all(cell & x for x in doubles), "missing protected class")
    return dict(doubletons=[x.bit_count() // 2 for x in doubles], mixed=mixed)


def check(name, order, verilog, prior=None):
    joint = construction(name, order)
    a, b = [Table(joint.n, (*joint.columns[:-3], col)) for col in joint.columns[-3:-1]]
    expected = [list(row) for row in joint.rows()]
    for device in ("circuit", "grating", "aperture"):
        if device == "aperture" and a.m > 9:
            continue
        f = realize(joint, device)
        if device == "circuit":
            if not verilog:
                continue
            matrices = verilog_replay.replay_family(f.as_dict())
        else:
            matrices = {
                k: optical_replay.replay(getattr(f, k).as_dict())
                for k in ("base", "left", "right", "control")
            }
        for j, arm in enumerate(("left", "right", "control"), start=-3):
            require(matrices[arm] == [r[:-3] + [r[j]] for r in expected], "independent physics")
        require(matrices["base"] == [r[:-3] for r in expected], "independent base")
    h = order + (2 if name == "same-rows-narrow" else 1)
    sides = []
    for j, t in enumerate((a, b)):
        oracle = Oracle(t)
        proof = coverage_proof(t, h)
        require(check_coverage(t, h, proof), "row certificate")
        rows = proof["result"]["rows"]
        v = oracle.value(h).solved
        info = dict(
            optimum=v,
            fixed=oracle.fixed(h)[0],
            forced=[p.solved for p in oracle.q(h)],
            status=[r["status"] for r in rows],
            price=[r["solve_loss"] for r in rows],
            miss_price=[r["miss_loss"] for r in rows],
            depth=[r["minimum_tests"] for r in rows],
        )
        if prior is None:
            wins = winning_sets(t, h)
            info["attainable_count"] = len(wins)
            info["optima"] = [indices(s) for s in wins if s.bit_count() == v]
            require(v == max(s.bit_count() for s in wins), "achievable count")
            for i, r in enumerate(rows):
                for k, choice in (("solve_loss", True), ("miss_loss", False)):
                    costs = [v - s.bit_count() for s in wins if bool((s >> i) & 1) == choice]
                    require(min(costs, default=None) == r[k], f"constraint {k}")
        else:
            base = prior["arms"][j]
            for k in ("optimum", "fixed"):
                require(info[k] == base[k] * (1 << (order - 2)), "lifted count")
            for i in range(t.n):
                r = i % prior["n"]
                for k in ("status", "price", "miss_price"):
                    require(info[k][i] == base[k][r], "copy has different obligation or price")
                d = base["depth"][r]
                require(info["depth"][i] == (None if d is None else d + order - 2), "copy depth")
        sides.append(info)
    require(
        sides[0]["fixed"] == sides[1]["fixed"] and sides[0]["optimum"] != sides[1]["optimum"],
        "missing separation",
    )
    return dict(
        name=name,
        order=order,
        n=a.n,
        width=a.m,
        budget=h,
        verilog=verilog,
        arms=sides,
        **subset_tests(a, b, order),
        **geometry(a, b),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verilog", action="store_true")
    p.add_argument(
        "--through",
        type=int,
        choices=range(2, 5),
        default=3,
        help="also test lifts of the headline example",
    )
    p.add_argument("--ratio", action="store_true", help="only the two-fold separation and lifts")
    args = p.parse_args()
    if args.ratio:
        rows = [check("ratio", 2, args.verilog)]
        for k in range(3, args.through + 1):
            rows.append(check("ratio", k, args.verilog, rows[0]))
        a, b = rows[0]["arms"]
        require(a["fixed"] == b["fixed"] == b["optimum"] == 1 and a["optimum"] == 2, "ratio")
        require(a["optima"] == [(10, 22)], "distinct optimal cases")
        print(json.dumps(rows, indent=2))
        return
    rows = [check(name, 2, args.verilog) for name in IDENTITIES]
    for k in range(3, args.through + 1):
        rows.append(check("same-rows", k, args.verilog, rows[0]))
    a, b = rows[0]["arms"]
    require(a["optima"] == [(2, 5, 12, 18)] and len(b["optima"]) == 16, "wrong headline family")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
