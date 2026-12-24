"""Dense controls for the sparse first-deadline population and path accounting."""

from collections import Counter
from itertools import product
from math import comb

from .device import Design


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


class Small(Design):
    """Use prescribed label maps and short address fields for full enumeration.

    These fixtures exercise the counting rules. They do not have the
    concentration properties used in the asymptotic proof.
    """

    def __init__(self, split, groups):
        self._dimensions(3, 6)
        self.split, self.groups = split, groups

    def location(self, x):
        return (True, 0) if x < self.split else (False, x % self.groups)

    @property
    def address_masses(self):
        return self.split, Counter(self.location(x)[1] for x in range(self.split, 8))


def direct(design, row, arm):
    """Pack each field separately, independently of the lazy test reader."""
    bits = []
    for word, width in ((row.a, design.d), (row.b, design.d), (row.p, design.q), (row.h, 1)):
        bits.extend((word >> k) & 1 for k in range(width))
    for g in range(design.d):
        if row.group == g:
            bits.extend((row.markers >> k) & 1 for k in range(3))
            bits.extend((row.auxiliary >> k) & 1 for k in range(design.q - 2))
        else:
            bits.extend([0] * (design.q + 1))
    bits.append(row.e_left if arm == "left" else row.e_right)
    return tuple(bits)


def exhaustive(split, groups):
    """Directly compare all policy leaves and counts, including impossible paths."""
    device = Small(split, groups)
    report = device.counts()
    rows = [r for j in range(device.proposals) if (r := device.row(j)) is not None]
    require(len(rows) == report["rows"], "population")
    require(Counter(r.kind for r in rows) == Counter(report["rows_by_kind"]), "composition")
    evidence = dict(split=split, groups=groups, rows=len(rows))
    for arm in ("left", "right"):
        words = set()
        ends = Counter()
        for r in rows:
            bits = direct(device, r, arm)
            require(bits not in words, "duplicate full word")
            words.add(bits)
            require(bits == tuple(device.read(r, arm, j) for j in range(device.width)), "read")
            ends[device.trace(r, arm)] += 1
        wins = sum(v == 1 for v in ends.values())
        require(wins == report[f"{arm}_policy"], "constructive policy count")
        evidence[arm] = wins
        for answers in product((0, 1), repeat=device.k + 1):
            plan = device.choices()
            j = next(plan)
            history = []
            for a in answers:
                history.append((j, a))
                try:
                    j = plan.send(a)
                except StopIteration:
                    break
            require(len(history) == device.k + 1, "length")
            require(device.terminal(arm, history) == ends[tuple(history)], "terminal multiplicity")
    return evidence


def formula_checks(prime):
    """Verify every majority pattern and the conditional count of pivotal bits."""
    device = Design(prime)
    mass = Counter()
    for bits in product((0, 1), repeat=prime):
        mask = sum(t << i for i, t in enumerate(bits))
        coeff = [sum(t**p for t, b in enumerate(bits) if b) % prime for p in range(1, 6)]
        special = sum(v * prime**i for i, v in enumerate(coeff[:4]))
        flag = int(coeff[-1] < (prime - 1) // 2)
        require(device.label(mask) == (flag, special), "residue order")
        block = special // device.n
        label_flipped = device.label(mask ^ (1 << block))
        count = 1 << (device.d - device.m)
        if flag:
            if label_flipped == (flag, special):
                count = 0
            else:
                count = comb(device.n - 1, device.n // 2) * (1 << ((device.n - 1) * (device.m - 1)))
        mass[special] += count
    edges, counted = device.address_masses
    require(mass == Counter(counted) and edges % 2 == 0, "address counts")
    require(sum(mass.values()) + edges == 1 << device.d, "mass")
    for key in range(1 << device.r):
        a, c = device.signal(key)
        full = a | (c << device.d)
        for pos in (0, 1, 2, 3, device.d - 1, device.d, device.k - 2):
            bit = ((key >> 1) & pos).bit_count() + (key & 1)
            require(full >> pos & 1 == bit % 2, "address signal")
    return dict(prime=prime, majority_patterns=1 << prime, signals=1 << device.r)
