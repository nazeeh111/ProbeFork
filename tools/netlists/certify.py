"""Reference dynamic program over actual words and exact omission frontiers."""

from __future__ import annotations

from fractions import Fraction
from functools import cache
from itertools import combinations
import math

from probefork import Oracle, Table

from .devices import require
from .systems import ROLES, cases, pack


def reference(columns, n=16):
    """Use sets of row IDs, independently of the native mask solver."""
    root = tuple(range(n))
    words = tuple(tuple(c >> i & 1 for c in columns) for i in root)

    def split(s, j):
        yes = tuple(i for i in s if words[i][j])
        if not yes or len(yes) == len(s):
            return None
        return yes, tuple(i for i in s if not words[i][j])

    @cache
    def best(s, h):
        if all(words[i] == words[s[0]] for i in s):
            return len(s), 0
        if not h:
            return 0, 0
        return max([(0, 0)] + [force(s, h, j) for j in range(len(columns))])

    def force(s, h, j):
        parts = split(s, j)
        if not parts:
            a, b = best(s, h - 1)
            return a, b - len(s)
        a, u = best(parts[0], h - 1)
        b, v = best(parts[1], h - 1)
        return a + b, u + v - len(s)

    def fixed(mask):
        groups = {}
        for word in words:
            key = tuple(word[j] for j in mask)
            groups.setdefault(key, set()).add(word)
        return sum(len(groups[tuple(word[j] for j in mask)]) == 1 for word in words)

    def report(b):
        choices = [best(root, b), *(force(root, b, j) for j in range(len(columns)))]
        subsets = combinations(range(len(columns)), b)
        batch = max(subsets, key=fixed)
        return dict(
            q=[x for x, _ in choices],
            cost=[-c for _, c in choices],
            fixed=fixed(batch),
            subset=sum(1 << i for i in batch),
        )

    return report


def refusal(columns, peer):
    """Smallest nonadaptive witness of an omitted response, possibly absent."""
    full = (1 << 16) - 1
    eliminated = [col ^ (full if bit else 0) for col, bit in zip(columns, peer, strict=True)]

    def contradicts(tests):
        lost = 0
        for j in tests:
            lost |= eliminated[j]
        return lost == full

    sizes = [
        sum(contradicts(J) for J in combinations(range(len(columns)), b))
        for b in range(len(columns) + 1)
    ]
    degree = next((i for i, count in enumerate(sizes) if count), None)
    return degree, sizes


def frontier(columns, peer, enabled):
    """Strict target at fixed prior support. X and Z are defined in FRONTIER.md."""
    marker = 1 << 16
    root = 2 * marker - 1
    menus = [c | (v << 16) for c, v in zip(columns, peer, strict=True)]
    if enabled:
        menus.append(marker)  # up to a fixed complement
    common = [
        sum(1 << k for k in range(16) if all((c >> i & 1) == (c >> k & 1) for c in columns))
        for i in range(16)
    ]

    @cache
    def best(live, h):
        real = live & (marker - 1)
        if not real:
            return 0, 0
        if live == common[(real & -real).bit_length() - 1]:
            return real.bit_count(), real.bit_count()
        x, z = 0, None if live & marker else 0
        if h:
            for test in menus:
                a = live & test
                if a and a != live:
                    xa, za = best(a, h - 1)
                    xb, zb = best(live ^ a, h - 1)
                    x = max(x, xa + xb)
                    if za is not None and zb is not None:
                        z = max(-1 if z is None else z, za + zb)
        return x, z

    def report(h):
        x, z = best(root, h)
        require(z is None or 0 <= z <= x <= 16, "inconsistent coverage frontier")
        p = None if z is None else str(Fraction(x - z, 16 + x - z))
        return dict(x=x, z=z, critical_prior=p, strict_opt=max(x, 0 if z is None else z + 1))

    return report


def utility_check(columns, peer, enabled, h, opt):
    """Two separate integer replications test X and Z as unconstrained optima.

    Doubling each declared row makes one more declared success worth more
    than detecting the peer. Seventeen peer copies enforce the opposite.
    In both cases the target isolates peer copies even when the sensor is absent.
    """

    def score(reps, weight):
        nominal = (1 << (16 * reps)) - 1
        foreign = ((1 << weight) - 1) << (16 * reps)
        copy = sum(1 << (16 * i) for i in range(reps))
        words = [x * copy + y * foreign for x, y in zip(columns, peer, strict=True)]
        groups = tuple(g * copy for g in Table(16, columns).blocks) + (foreign,)
        t = Table(16 * reps + weight, tuple(words + [foreign] if enabled else words))
        require(nominal | foreign == t.full, "incorrect multiplicities")
        return Oracle(t, groups).value(h).solved

    if opt["z"] is None:
        require(score(1, 17) == opt["x"], "spurious peer coverage")
    else:
        require(score(1, 17) == opt["z"] + 17, "wrong constrained optimum")
    require(score(2, 1) // 2 == opt["x"], "wrong nominal optimum")
    require(score(1, 1) == opt["strict_opt"], "wrong uniform optimum")


def calculations(row, side, *, checked):
    cols = row["columns"][side]
    solve = reference(cols)
    peer = row.get("peer", {}).get(side)
    if peer is not None:
        minimum, counts = refusal(cols, peer)
        control = frontier(cols, peer, False)
        augmented = Table(17, tuple(c + (v << 16) for c, v in zip(cols, peer, strict=True)))
        control_free = Oracle(augmented)
        if row["capability"]:
            added = frontier(cols, peer, True)
    for h in (3, 4):
        report = dict(id=row["id"], role=side, budget=h, **solve(h))
        if peer is not None:
            base = control(h)
            require(
                (base["z"] is not None) == (minimum is not None and minimum <= h),
                "detectability contradiction",
            )
            report.update(
                minimum=minimum,
                refuting=counts[h],
                batches=math.comb(len(cols), h),
                control=base,
                control_free=control_free.value(h).solved,
            )
            if checked:
                utility_check(cols, peer, False, h, base)
            if row["capability"]:
                sentinel = added(h)
                forced = solve(h - 1)["q"][0]
                require(
                    sentinel["x"] >= base["x"] and sentinel["z"] >= max(forced, base["z"] or 0),
                    "additional capability reduced strict coverage",
                )
                report.update(sentinel=sentinel, forced=forced)
                if checked:
                    utility_check(cols, peer, True, h, sentinel)
        yield report


def compute(folder, *, checked=True):
    rows = []
    for item in cases(folder):
        for role in ROLES[item["regime"]]:
            rows.extend(calculations(item, role, checked=checked))
        if len(rows) % 128 == 0:
            print(item["id"], len(rows), "menu/budget pairs", flush=True)
    pack(folder / "reference.jsonl.gz", rows)
    print("Reference results", len(rows), flush=True)
