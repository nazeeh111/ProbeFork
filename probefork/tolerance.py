"""Two experiments where one possible faulty reading changes what can be certified.

See docs/tolerance.md. Both arms match all noiseless subset profiles and
labeled laws through k. With k+1 tests, arm B never permits a certificate
valid for every single fault. Arm A can cover nearly all clean records.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb

from .core import Table


@dataclass(frozen=True)
class Coverage:
    order: int
    budget: int
    tests: int
    groups: int
    length: int
    rows: int
    clean: int

    @property
    def rate(self) -> Fraction:
        """Optimal one-error certificate coverage conditioned on a clean record in A."""
        return Fraction(self.clean, self.rows)

    def weighted(self, error: Fraction = Fraction(1, 10)) -> Fraction:
        """A's exact success. The single error, if present, is uniform over the menu."""
        if not 0 <= error <= 1:
            raise ValueError("expected an error probability")
        return self.rate * (1 - Fraction(error) * self.budget / self.tests)


def coverage(order: int) -> Coverage:
    """Compute the exact count analytically, without building an exponential table."""
    if type(order) is not int or order < 3:
        raise ValueError("expected an order of at least three")
    q = order + 1
    d = q.bit_length() - 1
    h = (q - d - 1) // d
    h = max(1, h - int(h % 2 == 0))
    half = 1 << order
    t = half >> d
    if q == 4:
        clean = 1
    else:
        # Equal counts on odd and even words satisfying all block constraints.
        # One failed block on its boundary also neighbors an odd common word.
        neighbors = t + d * ((2 * t) >> h) * comb(h, (h + 1) // 2)
        clean = (half - neighbors) * (2**d - 1) // (2**d)
    return Coverage(order, q, q + 1, d, h, half + 2 * t, clean)


def _labels(q, d):
    # Reserve the last d+1 bits for independent group label and parity.
    units = [1 << j for j in range(d)]
    front = [i for i in range(1 << d) if i and i not in units]
    return front + [0] * (q - (1 << d)) + units + [0]


def tolerant_pair(order: int = 3) -> tuple[Table, Table]:
    """The first q-1 word coordinates, flag, then the changing qth coordinate."""
    if type(order) is not int or not 3 <= order <= 12:
        raise ValueError("explicit construction supports orders 3 through 12")
    info = coverage(order)
    q, d, h = info.budget, info.groups, info.length
    labels = _labels(q, d)
    segments = [((1 << h) - 1) << (j * h) for j in range(d)]
    common = []
    for word in range(1 << q):
        if word.bit_count() & 1:
            take = all((word & mask).bit_count() <= h // 2 for mask in segments)
        else:
            tag = 0
            for j, label in enumerate(labels):
                if word >> j & 1:
                    tag ^= label
            take = tag == 0
        if take:
            common.append(word)
    return _pair(order, common)


def finite_pair(order: int = 3, *, blocked: bool = False) -> tuple[Table, Table]:
    """A largest clean coverage gap at orders three and four.

    With blocked=True require no one-error certificate on the right.
    See tools/boundary/flags.cpp for the finite enumerations.
    """
    if type(order) is not int or order not in (3, 4):
        raise ValueError("finite extremizers are supplied for orders 3 and 4")
    even, odd = (129, 9) if order == 3 else (1680, 23) if blocked else (6160, 22)
    # The masks are indexed by prefixes deleting x_q. Append the unique
    # final bit putting each selected prefix in the desired parity half.
    common = sorted(
        w | (((w.bit_count() & 1) ^ parity) << order)
        for parity, mask in enumerate((even, odd))
        for w in range(1 << order)
        if mask >> w & 1
    )
    return _pair(order, common)


def _pair(order, common):
    n = 1 << order

    def panel(parity):
        old = [*range(n), *(w & (n - 1) for w in common)]
        new = [(w.bit_count() & 1) ^ parity for w in range(n)] + [w >> order for w in common]
        cols = [sum(((x >> j) & 1) << i for i, x in enumerate(old)) for j in range(order)]
        flag = ((1 << len(common)) - 1) << n
        return Table(n + len(common), (*cols, flag, sum(x << i for i, x in enumerate(new))))

    return panel(0), panel(1)


def laboratory(order=3, *, finite=False, blocked=False) -> Table:
    """Join both choices with a balanced control constant on every old class."""
    a, b = finite_pair(order, blocked=blocked) if finite or blocked else tolerant_pair(order)
    flag = a.columns[-2]
    # On the flag-zero face, the old measurements take all possible values.
    # XOR of the first two is balanced and distinct from any single old test.
    control = (a.columns[0] ^ a.columns[1]) & ~flag
    goal = (a.columns[-1] & flag).bit_count()
    blocks = Table(a.n, a.columns[:-1]).blocks
    for group in sorted((s for s in blocks if s & flag), key=int.bit_count, reverse=True):
        if (w := group.bit_count()) <= goal:
            control |= group
            goal -= w
    if goal:
        raise ValueError("cannot match the control marginal")
    return Table(a.n, (*a.columns, b.columns[-1], control))
