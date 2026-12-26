"""Check finite steps in the population bounds on all released exact optima."""

from collections import Counter
from fractions import Fraction as F
from itertools import accumulate, combinations, product
import json
from math import comb, lcm, prod
from pathlib import Path
from random import Random

from tools.packcheck import read
from .linear import require
from .translation import extra

ROOT = Path(__file__).parents[1]/"resetlp"


def depth_sets(limit, left, first=1):
    yield ()
    for d in range(first, min(limit, left)+1):
        for tail in depth_sets(limit, left-d, d+1):
            yield (d, *tail)


def ranks(limit):
    """Explicit successful finite assignments of the vectors used for path addresses."""
    rng = Random(limit+8193)
    vectors = {d: [rng.getrandbits(3*limit+1) for _ in range(d-1)] for d in range(1, limit+1)}
    checked = 0
    for levels in depth_sets(limit, 2*limit):
        pivots = {}
        for d in levels:
            for value in vectors[d]:
                pivot = value.bit_length()
                while pivot in pivots:
                    value ^= pivots[pivot]
                    pivot = value.bit_length()
                require(value, "dependent address bits", levels)
                pivots[pivot] = value
        checked += 1
    return checked


def address_check(record):
    """Use the even-parity half of the 10-bit product at D=5."""
    require(record["budget"] == 7, "seven purchases")
    seeds = []
    for u in range(512):
        word = u | ((u.bit_count() % 2) << 9)
        seeds.append({d: (word >> comb(d-1, 2)) % (1 << (d-1)) for d in range(1, 6)})
    for depths in depth_sets(5, 10):
        counts = Counter(tuple(seed[d] for d in depths) for seed in seeds)
        require(len(counts) == 1 << sum(d-1 for d in depths) and len(set(counts.values())) == 1,
                "addresses not jointly uniform", depths)
    masses = list(map(F, record["increments"]))
    checked, best = 0, F(0)
    for depths in depth_sets(5, 5):
        for sizes in product(*(range(1, min(5, 1 << (d-1))+1) for d in depths)):
            pack = dict(zip(depths, sizes, strict=True))
            cost = sum(d+extra(r) for d, r in pack.items())
            if cost > 5:
                continue
            weighted = F(0)
            for i, weight in enumerate(masses, 1):
                selected = {d: r for d, r in pack.items() if d >= i}
                count = sum(any(seed[d] < r for d, r in selected.items()) for seed in seeds)
                expected = 1-prod(1-F(r, 1 << (d-1)) for d, r in selected.items())
                require(F(count, len(seeds)) == expected, "packing probability")
                weighted += weight*expected
            best = max(best, weighted*(1-F(1, 1 << (6-cost))))
            checked += 1
    require(best == 1, "fixed optimum")
    total = incomplete = 0
    for first in range(1, 6):
        active = range(first, 6)
        positions = [(d, j) for d in active for j in range(d)]
        kept = {a for a in product(*(range(d) for d in active)) if sum(a) <= 5}
        require(len(kept) <= comb(10, 5), "too many blockers")
        for size in range(6):
            for chosen in combinations(positions, size):
                total += 1
                missed = tuple(next((j for j in range(d) if (d, j) not in chosen), None)
                               for d in active)
                if None not in missed:
                    incomplete += 1
                    require(missed in kept, "missing blocker")
    return checked, total, incomplete


def saturation(row):
    """At each ordinary cost carry the union of depths in every maximizing prefix."""
    limit = row["budget"]-2
    length = limit.bit_length()
    high, forced = length+1, 3*length+2
    x = list(accumulate(map(F, row["increments"])))
    denom = lcm(*(v.denominator for v in x))
    unit = denom << (limit+1)
    best = {0: (0, 0)}
    tight = tested = 0
    costs = [extra(q) for q in range(1, limit+1)]
    for d, mass in enumerate(x, 1):
        parents = 1 << (d-1)
        cap = min(F(parents, q)/(1-F(1, 1 << (limit+1-d-e)))
                  for q, e in enumerate(costs, 1) if d+e <= limit and q <= parents)
        require(mass <= cap, "invalid single-depth price")
        if d >= forced:
            require(mass == cap, "missing forced value", d)
            tested += 1
        new = best.copy()
        for cost, (value, depths) in best.items():
            if cost+d > limit:
                continue
            step, rem = divmod(int(unit*mass)-value, parents)
            require(rem == 0, "integer scale")
            for r, e in enumerate(costs, 1):
                used = d+e+cost
                if used > limit or r > parents:
                    break
                updated = value+r*step
                draws = limit+2-used
                lhs = updated*((1 << (draws-1))-1)
                require(lhs <= unit << (draws-1), "fixed proof constraint")
                if lhs == unit << (draws-1):
                    tight += 1
                    require(draws <= forced+length+3, "excessive sensor count")
                    if d >= forced:
                        require(not depths >> high, "two high groups in a tight row")
                old, mask = new.get(used, (-1, 0))
                if updated >= old:
                    new[used] = updated, depths | (1 << d) | (mask if updated == old else 0)
        best = new
    return tested, tight, denom.bit_length()


def check():
    records = []
    for name in ("certificates.json", "extended.json"):
        path = ROOT/name
        read(path)
        records.extend(json.loads(path.read_bytes()))
    roster = [*range(3, 21), 24, 32, 48, 64, 96, 128]
    require([r["budget"] for r in records] == roster, "wrong budget roster")
    result = [saturation(row) for row in records]
    require(sum(v[0] for v in result) == 272 and result[-1][0] == 104, "coordinate count")
    require(address_check(records[4]) == (15, 10417, 8128), "address coverage")
    require([ranks(limit) for limit in (10, 15, 20)] == [252, 1550, 7139], "address ranks")
    return result


if __name__ == "__main__":
    rows = check()
    print("Verified", len(rows), "exact optima and", sum(v[0] for v in rows),
          "forced coordinates. At budget 128 the common denominator uses", rows[-1][-1], "bits.")
    print("All address, coverage and blocker checks passed.")
