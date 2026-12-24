"""Exact optimization on projected words. No dependency on the package under test."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple


@dataclass(frozen=True)
class Table:
    name: str
    order: int
    width: int
    arms: tuple[tuple[int, ...], tuple[int, ...]]

    @property
    def size(self) -> int:
        return len(self.arms[0])


def seeds():
    """Column masks from first-horizon.tex and rows-proof.tex, low bit first."""
    for n, ordinary, alternatives in (
        (30, (638186392, 946740766, 1066377184, 1072700416, 1073733632),
         (357390677, 725796557)),
        (38, (168435331992, 273906925566, 154721139936, 274745671424, 240520249344,
              274875809792), (97263135316, 178833218220)),
    ):
        arms = tuple(
            tuple(sum(((col >> i) & 1) << j for j, col in enumerate((*ordinary, e)))
                  for i in range(n))
            for e in alternatives
        )
        yield Table(f"seed{n}", 2, len(ordinary) + 1, arms)


def family(k: int, guarded: bool) -> Table:
    """Build full words from the context and named bits in feedback.tex."""
    L = 1 << (k - 1)
    width = k + (4 if guarded else 2)
    rows = []
    for c, p, u in product(range(L), range(2), range(2)):
        e = p ^ (c.bit_count() % 2)
        xy = u << p
        rows.append((c, xy, e, 1 - e))
    if guarded:
        for c in (0, 1):
            rows.extend(((c, 4, 0, 0), (c, 4, 1, 1), (c, 12, 0, 0)))
        rows.extend(((2, 5, 0, 1), (2, 5, 1, 0)))

    def arm(j):
        return tuple(c + L * flags + (e[j] << (width - 1)) for c, flags, *e in rows)

    return Table(f"{'guard' if guarded else 'core'}{k}", k, width, (arm(0), arm(1)))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


class Line(NamedTuple):
    count: Q
    gain: Q
    cost: Q
    extra: Q

    def at(self, x):
        return self.count + x * self.gain, self.cost + x * self.extra


def weights(channel, x):
    """P(symbol | bit) times 2*denominator, and twice the derivatives."""
    a, b = x.numerator, x.denominator
    if channel == "flip":
        return (((b + a, 1), (b - a, -1)), ((b - a, -1), (b + a, 1)))
    if channel == "erase":
        return (
            ((2 * a, 2), (0, 0), (2 * (b - a), -2)),
            ((0, 0), (2 * a, 2), (2 * (b - a), -2)),
        )
    raise ValueError(channel)


def terminal(n, menu, laws, scale, direction):
    """Choose separately after each output symbol, including the option to stop."""
    if n == 1:
        return 2 * scale, 0, 0, 0
    # With a jointly useful test, or no useful test, there is one
    # deterministic symbol and no question. Otherwise ask about the
    # first productive test of the first arm that has one.
    p = q = ((scale, 0),)
    if not any(u and v for u, v in menu):
        question = next((option for arm in (0, 1) for option in menu if option[arm]), None)
        if question:
            p, q = (laws[int(success > 0)] for success in question)
    value = slope = cost = extra = 0
    for (a, da), (b, db) in zip(p, q, strict=True):
        best = (0, 0, 0, 0)
        for u, v in menu:
            candidate = (
                a * u + b * v,
                direction * (da * u + db * v),
                -n * (a + b),
                -direction * n * (da + db),
            )
            best = max(best, candidate)
        value += best[0]
        slope += best[1]
        cost += best[2]
        extra += best[3]
    return value, slope, cost, extra


class Experiment:
    """One state per (purchased subset, response word) through the disclosure."""

    def __init__(self, table: Table):
        self.table = table
        k = table.order
        tests = tuple(1 << i for i in range(table.width))
        frequencies = {}
        first_difference = table.width + 1
        for arm in table.arms:
            require(len(arm) == table.size == len(set(arm)), "invalid full words")
        for mask in range(1 << table.width):
            a, b = (Counter(w & mask for w in arm) for arm in table.arms)
            require(sorted(a.values()) == sorted(b.values()), "batch profiles differ")
            require(all((a[u & mask] == 1) == (b[v & mask] == 1)
                        for u, v in zip(*table.arms, strict=True)), "named successes differ")
            if a != b:
                first_difference = min(first_difference, mask.bit_count())
            if mask.bit_count() <= k + 1:
                frequencies[mask] = a, b
        require(first_difference == k + 1, "wrong order of first labeled difference")

        # Index zero is an unreachable outcome. Keep constant tests in the menu.
        self.layers = [[] for _ in range(k)]
        self.endings = []
        self.history_count = 0
        indices = {}
        for depth in range(k, -1, -1):
            current = {}
            # After projecting every history, share subproblems only when
            # the whole menu of consequences agrees, including its order.
            layer = self.endings if depth == k else self.layers[depth]
            keys = {}
            for mask, (dist, _) in frequencies.items():
                if mask.bit_count() != depth:
                    continue
                unused = [t for t in tests if not mask & t]
                for w, n in dist.items():
                    if depth == k:
                        menu = tuple(
                            tuple((d[w] == 1) + (d[w | t] == 1) for d in frequencies[mask | t])
                            for t in unused
                        )
                    else:
                        menu = tuple(
                            (indices.get((mask | t, w), 0), indices.get((mask | t, w | t), 0))
                            for t in unused
                        )
                    key = n, menu
                    if key not in keys:
                        layer.append(key)
                        keys[key] = len(layer)
                    current[mask, w] = keys[key]
            self.history_count += len(current)
            indices = current

    def known(self, arm):
        """Separate single-arm optimization with no disclosure."""
        values = [(0, 0)]
        for n, menu in self.endings:
            solved = max(pair[arm] for pair in menu)
            values.append(max((int(n == 1), 0), (solved, -n)))
        for layer in reversed(self.layers):
            parent = [(0, 0)]
            for n, children in layer:
                best = (int(n == 1), 0)
                for i, j in children:
                    a, b = values[i], values[j]
                    best = max(best, (a[0] + b[0], a[1] + b[1] - n))
                parent.append(best)
            values = parent
        return values[1][0], -values[1][1]

    def solve(self, channel, x, direction=0, first=None):
        """Lexicographic optimum at x, or on the indicated open side of x."""
        laws = weights(channel, x)
        scale = 2 * x.denominator
        # Ranks compare success, its signed derivative, negative cost,
        # then negative signed cost derivative. A zero direction drops
        # both derivatives, including for policies optimal at one point.
        zero = (0, 0, 0, 0)
        values = [zero] + [terminal(n, menu, laws, scale, direction) for n, menu in self.endings]
        for depth in reversed(range(self.table.order)):
            parent = [zero]
            for n, children in self.layers[depth]:
                best = (2 * scale, 0, 0, 0) if n == 1 else zero
                if depth == 0 and first is not None:
                    children = (children[first],)
                charge = 2 * n * scale
                for i, j in children:
                    a, b = values[i], values[j]
                    candidate = (a[0]+b[0], a[1]+b[1], a[2]+b[2]-charge, a[3]+b[3])
                    if candidate > best:
                        best = candidate
                parent.append(best)
            values = parent
        value, gradient, expense, change = values[1]
        gain, extra = Q(direction * gradient, 2), Q(-direction * change, 2)
        return Line(Q(value, scale) - x * gain, gain, Q(-expense, scale) - x * extra, extra)

    def intervals(self, channel, first=None):
        """Recover every open segment by intersecting endpoint witnesses."""
        @cache
        def side(x, direction):
            return self.solve(channel, x, direction, first)

        def split(lo, hi):
            left, right = side(lo, 1), side(hi, -1)
            if left == right:
                yield lo, hi, left
                return
            if left.gain != right.gain:
                cross = (left.count - right.count) / (right.gain - left.gain)
            else:
                require(left.count == right.count, "parallel distinct success lines")
                cross = (left.cost - right.cost) / (right.extra - left.extra)
            require(lo < cross < hi, (lo, hi, cross))
            yield from split(lo, cross)
            yield from split(cross, hi)

        pieces = []
        for lo, hi, line in split(Q(0), Q(1)):
            if pieces and pieces[-1][-1] == line:
                lo = pieces.pop()[0]
            pieces.append((lo, hi, line))
        side.cache_clear()
        return pieces
