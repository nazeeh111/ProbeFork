"""Solve the observed menus from response words and independently mark fixed winners."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations

import numpy as np

from . import require
from .population import SIZES, compare_prior, load, orbit_check


def exhaustive(words, m):
    """Enumerate the children of every allowable forced first purchase.

    The reader stops on singleton, and otherwise keeps measuring to the deadline.
    Also track a separate tie cost when hopeless branches may stop.
    There is no access to a witness statistic or an optimal-branch table.
    """

    @cache
    def choose(live, depth):
        if depth == 0 or len(live) == 1:
            return int(len(live) == 1), 0, 0
        choices = [split(live, depth, j) for j in range(m)]
        best, strict = max((v, p) for v, p, _ in choices)
        allow = max(stop for v, _, stop in choices if v == best) if best else 0
        return best, strict, allow

    def split(live, depth, j):
        low = tuple(w for w in live if not (w >> j & 1))
        if not low or len(low) == len(live):
            return -1, 0, 0
        high = tuple(w for w in live if w >> j & 1)
        a, u, s = choose(low, depth - 1)
        b, v, t = choose(high, depth - 1)
        return a + b, u + v - len(live), s + t - len(live)

    forced = tuple(split(words, 3, j) for j in range(m))
    choose.cache_clear()
    require(all(v >= 0 and strict <= allow for v, strict, allow in forced), "unsplittable opening")
    return forced


def batches(words, m):
    """For every batch label each individually successful name."""
    flags = []
    profiles = []
    low = {}
    for mask in range(1 << m):
        labels = [w & mask for w in words]
        freq = Counter(labels)
        profiles.append(sorted(freq.values()))
        flags.append(sum(1 << i for i, y in enumerate(labels) if freq[y] == 1))
        if mask.bit_count() <= 2:
            low[mask] = freq
    return flags, profiles, low


def static(words, m, flags):
    """Count winning (name, last test) incidences in every two-reading cell.

    A triple that certifies a name contributes once for each possible ordering
    of its first two tests. Derive the count by intersecting certificate sets
    with the associated cell. The terminal calculation uses literal readings.
    """
    n = len(words)
    full = (1 << n) - 1
    cols = [sum(1 << i for i, w in enumerate(words) if w >> j & 1) for j in range(m)]
    size = np.zeros((m, m, 2, 2), dtype=np.int16)
    tickets = np.zeros_like(size)
    third = np.zeros((*size.shape, m), dtype=np.int16)
    # Padded arrays retain even the repeated-test projection. These
    # positions provide sizes but cannot support a legal second test.
    for i in range(m):
        for b, r in enumerate((full ^ cols[i], cols[i])):
            size[i, i, b, b] = r.bit_count()
            third[i, i, b, b] = [(r & c).bit_count() for c in cols]
    for i, j in combinations(range(m), 2):
        base = (1 << i) | (1 << j)
        last = [k for k in range(m) if k != i and k != j]
        for b, x in enumerate((full ^ cols[i], cols[i])):
            for c, y in enumerate((full ^ cols[j], cols[j])):
                r = x & y
                s = r.bit_count()
                h = sum((r & flags[base | (1 << k)]).bit_count() for k in last)
                ones = [(r & col).bit_count() for col in cols]
                for k in last:
                    require(
                        (r & flags[base | (1 << k)]).bit_count()
                        == int(ones[k] == 1) + int(s - ones[k] == 1),
                        "fixed triple",
                    )
                for pos in ((i, j, b, c), (j, i, c, b)):
                    size[pos] = s
                    tickets[pos] = h
                    third[pos] = ones
    triple = [v.bit_count() for x, v in enumerate(flags) if x.bit_count() == 3]
    require(int(tickets.sum()) == 6 * sum(triple), "certificate mass")
    return size, tickets, third, max(triple)


@dataclass
class Cases:
    """One population size, flattened in input order with both arms consecutive."""

    ids: np.ndarray
    weights: np.ndarray
    words: np.ndarray
    count: np.ndarray  # arm, j, a, b, c
    h: np.ndarray
    ones: np.ndarray  # arm, j, a, b, c, last index
    fixed: np.ndarray
    forced: np.ndarray
    cost: np.ndarray
    optional: np.ndarray

    @property
    def m(self):
        return self.count.shape[1]

    @property
    def n(self):
        return self.words.shape[1]

    @property
    def arms(self):
        return len(self.words)

    def agreement(self):
        """Equality of corresponding displayed cells before encoding features."""

        def matches(values):
            pairs = values.reshape(len(self.ids), 2, -1)
            return (pairs[:, 0] == pairs[:, 1]).all(axis=-1)

        require(matches(self.count).all(), "two-test labels")
        evidence = {
            "total": matches(self.h.sum(axis=(-2, -1))),
            "marginal": matches(self.h.sum(axis=-1)) & matches(self.h.sum(axis=-2)),
            "joint": matches(self.h),
        }
        require(evidence["total"].all(), "total channel distinguished a pair")
        require(not evidence["joint"].any(), "indistinguishable full channel")
        return {k: [int(v.sum()), int(v @ self.weights)] for k, v in evidence.items()}

    def bounds(self):
        """Compare the sufficient statistic and cost to unrestrained tree search."""
        n = self.count
        last = np.where(n <= 2, n, self.h > 0)
        split = n.min(axis=-1) > 0
        f = last.sum(axis=-1)
        # An already singleton first branch contributes one without a purchase.
        first_n = n.sum(axis=-1).max(axis=2)
        value = np.where(first_n == 1, 1, np.where(split, f, -1).max(axis=2))
        require((value >= 0).all(), "no second split")
        require(np.array_equal(value.sum(axis=-1), self.forced), "analytical opening")
        # Cost of reaching the first split is N. Every active second branch
        # pays one per remaining name, as does every nonsingleton third branch.
        charges = (n * (n > 1)).sum(axis=-1) + n.sum(axis=-1)
        best = split & (f == value[:, :, None, :])
        cost = np.where(first_n == 1, 0, np.where(best, charges, 1000).min(axis=2))
        require(np.array_equal(cost.sum(axis=-1) + self.n, self.cost), "forced expenditure")
        paired = self.forced.reshape(len(self.ids), 2, self.m)
        open_best = paired.max(axis=-1).sum(axis=-1)
        common = paired.sum(axis=1).max(axis=-1)
        require((open_best > common).all(), "missing opening conflict")
        return {
            "free": int(open_best @ self.weights),
            "shared": int(common @ self.weights),
            "fixed": int(self.fixed.reshape(-1, 2).sum(axis=-1) @ self.weights),
            "denominator": int(2 * self.n * self.weights.sum()),
        }

    def summary(self):
        return dict(
            width=self.m,
            pairs=len(self.ids),
            population=int(self.weights.sum()),
            agree=self.agreement(),
            bounds=self.bounds(),
        )


def verify_menu(p):
    a, b = [batches(arm, p.width) for arm in p.words]
    require(a[1] == b[1], "profile difference")
    require(a[2] == b[2], "low-order laws")
    if p.width >= 6:
        require(a[0] == b[0], "different named diagnoses")
    for words, flags in zip(p.words, (a[0], b[0]), strict=True):
        values, costs, optional = zip(*exhaustive(words, p.width), strict=True)
        yield (
            words,
            *static(words, p.width, flags),
            values,
            [-c for c in costs],
            [-c for c in optional],
        )


def batches_by_size(m, *, prior=True):
    data = load(m)
    prior_check = np.zeros((len(data), 2, m), np.int16)
    for n in SIZES[m]:
        ids = [i for i, p in enumerate(data) if p.n == n]
        weights = [data[i].weight for i in ids]
        rows = [row for i in ids for row in verify_menu(data[i])]
        arrays = [np.asarray(field) for field in zip(*rows, strict=True)]
        group = Cases(np.array(ids), np.array(weights, np.int64), *arrays)
        prior_check[ids] = group.forced.reshape(-1, 2, m)
        yield group
    if prior:
        compare_prior(data, prior_check)


def across(entries):
    mass = sum(int(r["population"]) for r in entries)
    return {
        key: str(
            sum(
                Fraction(r["bounds"][key], r["bounds"]["denominator"]) * r["population"]
                for r in entries
            )
            / mass
        )
        for key in ("free", "shared", "fixed")
    }


def overview():
    result = {}
    for m in (5, 6, 7):
        by_size = {str(group.n): group.summary() for group in batches_by_size(m)}
        result[str(m)] = {
            "by_size": by_size,
            "rates": across([v for k, v in by_size.items() if k != "16"]),
        }
        if m < 7:
            result[str(m)]["orbits"] = orbit_check(load(m))
    return result


if __name__ == "__main__":
    import json
    from . import pin

    pin()
    print(json.dumps(overview(), sort_keys=True, indent=2))
