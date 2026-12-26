"""Choose experiments using fixed-batch statistics and at most two extra bits per batch.

Histograms use little-endian pattern indices within each sorted batch.
The reporting device has the response table. The planner takes only counts
and a separate sequence of orientation bits. An external reader must still
associate the measured evidence with the names of the surviving candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import combinations
from math import comb

from .core import History, Table, _measurements
from .oracle import Value

Counts = tuple[int, ...]
Batch = tuple[int, ...]


def _insert(x, p, b=0):
    """Insert the bit b at index p of x."""
    return x + (x >> p << p) + (b << p)


def _delete(x, p):
    return (x & ((1 << p) - 1)) | (x >> (p + 1) << p)


def _sum_out(values, p):
    return tuple(values[_insert(x, p)] + values[_insert(x, p, 1)]
                 for x in range(len(values) // 2))


def _wins(values):
    return tuple(int(n == 1) for n in values)


def _pairs(values, h):
    """All (h-2)-way margins, indexed by the two omitted positions."""
    return tuple(_sum_out(_sum_out(values, j), i) for i, j in combinations(range(h), 2))


@lru_cache(maxsize=1024)
def _margins(values, h, r):
    if r == h-2:
        return _pairs(values, h)
    if r == 0:
        return ((sum(values),),)
    reports = []
    for missing in combinations(range(h), h-r):
        row = values
        for j in reversed(missing):
            row = _sum_out(row, j)
        reports.append(row)
    return tuple(reports)


def _resolution(h, r):
    if r is None:
        return h-2
    _require(type(r) is int and 0 <= r < h, "winner resolution must be 0 through budget-1")
    return r


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _counts(row, n):
    return type(row) is tuple and len(row) == n and all(type(v) is int and v >= 0 for v in row)


def _dimensions(m, h):
    _require(type(m) is int and type(h) is int and 3 <= h <= m,
             "use a budget of at least three and no more than the number of tests")


def _counts_on(table, axes):
    cells = [table.full]
    for axis in axes:
        col = table.columns[axis]
        cells = [v & ~col for v in cells] + [v & col for v in cells]
    return tuple(v.bit_count() for v in cells)


def _candidates(faces, reports, resolution=None, *, cap=None):
    """Singleton indicators compatible with one batch. No enumeration over N."""
    h = len(faces)
    q = 1 << h
    r = _resolution(h, resolution)
    _require(type(reports) is tuple and len(reports) == comb(h, r)
             and all(_counts(row, 1 << r) for row in reports), "malformed winner counts")
    total = sum(reports[0])
    _require(all(sum(row) == total for row in reports), "inconsistent winner count")

    # Assign count zero to pattern zero provisionally. Every edge of the
    # binary cube specifies the sum at its endpoints.
    base = [0]
    for x in range(1, q):
        i = (x & -x).bit_length()-1
        base.append(faces[i][_delete(x, i)] - base[x ^ (1 << i)])
    _require(all(_sum_out(base, i) == row for i, row in enumerate(faces)),
             "inconsistent faces")
    even = tuple(x for x in range(q) if x.bit_count() % 2 == 0)
    odd = tuple(x for x in range(q) if x.bit_count() % 2)
    low = -min(base[x] for x in even)
    high = min(base[x] for x in odd)
    if cap is not None:
        # Distinct full words permit at most 2^(m-h) names in a cell.
        low = max(low, max(base[x]-cap for x in odd))
        high = min(high, min(cap-base[x] for x in even))
    _require(low <= high, "no feasible count table")

    # A singleton requires the offset to be within one unit of an endpoint.
    # If no singleton is reported, also try an interior point when possible.
    offsets = {low, low+1, high-1, high}
    if not total:
        offsets.add(low+2)
    possible = []
    for d in sorted(v for v in offsets if low <= v <= high):
        row = _wins(n + (-d if x.bit_count() % 2 else d) for x, n in enumerate(base))
        if _margins(row, h, r) == reports:
            if not total:
                return (row,)
            possible.append(row)
    limit = 4 if r < h//2 else 2
    _require(0 < len(possible) <= limit, "no compatible singleton pattern")
    return tuple(possible)


@dataclass(frozen=True)
class BatchMargins:
    """Aggregate predictions. No row labels, recorded trials or adaptive values.

    In lexicographic batch order, faces count the words on each (h-1)-set.
    For each h-set, hits gives its singleton counts grouped by every r-set
    within it. The resolution r defaults to h-2. Order the margins by the
    tuple of positions omitted.
    """

    width: int
    budget: int
    faces: tuple[Counts, ...]
    hits: tuple[tuple[Counts, ...], ...]
    resolution: int | None = None

    @classmethod
    def collect(cls, table: Table, budget: int, *, resolution: int | None = None
                ) -> tuple[BatchMargins, Counts]:
        """Return the coarse margins and, separately, all required bits."""
        _dimensions(table.m, budget)
        r = _resolution(budget, resolution)
        _require(len(table.blocks) == table.n, "the complete response words must be distinct")
        tests = range(table.m)
        faces = tuple(_counts_on(table, j) for j in combinations(tests, budget-1))
        winners = {j: _wins(_counts_on(table, j)) for j in combinations(tests, budget)}
        hits = tuple(_margins(v, budget, r) for v in winners.values())
        margins = cls(table.m, budget, faces, hits, r)
        decoder = BatchDecoder(margins)
        bits = []
        for j, width in zip(decoder.questions, decoder.bit_widths, strict=True):
            index = decoder._possible[j].index(winners[j])
            bits.extend((index >> t) & 1 for t in range(width))
        return margins, tuple(bits)


class BatchDecoder:
    """Reconstruct the value of experiments without a candidate-level simulator.

    This checks the local count constraints. The input is assumed to come
    from a common binary response table with distinct complete responses.
    A locally valid orientation need not extend to such a table.
    """

    def __init__(self, margins: BatchMargins):
        m, h = margins.width, margins.budget
        _dimensions(m, h)
        self.width, self.budget = m, h
        self.resolution = _resolution(h, margins.resolution)
        tests = range(m)
        _require(type(margins.faces) is tuple and type(margins.hits) is tuple,
                 "use immutable counts")
        self._mass = dict(zip(combinations(tests, h-1), margins.faces, strict=True))
        _require(all(_counts(f, 1 << (h-1)) for f in self._mass.values()),
                 "malformed reading counts")
        self._possible = {}
        for j, report in zip(combinations(tests, h), margins.hits, strict=True):
            faces = tuple(self._mass[j[:i]+j[i+1:]] for i in range(h))
            self._possible[j] = _candidates(faces, report, self.resolution, cap=1 << (m-h))
        # With h-1 readings reported, every final test yield is already
        # known. The terminal singleton identifier can still be ambiguous.
        self.questions = tuple(j for j, options in self._possible.items()
                               if len(options) > 1 and self.resolution < h-1 and m > h)
        self.bit_widths = tuple((len(self._possible[j])-1).bit_length() for j in self.questions)
        # Lower-order counts are projections of any one-test extension.
        for size in range(h-2, -1, -1):
            for j in combinations(tests, size):
                extra = next(i for i in tests if i not in j)
                ext = tuple(sorted((*j, extra)))
                self._mass[j] = _sum_out(self._mass[ext], ext.index(extra))
        self.n = self._mass[()][0]
        _require(self.n > 0, "empty population")

    def policy(self, bits: Counts) -> BatchPolicy:
        """Give the choices in question order, low bit first within each index."""
        _require(_counts(bits, sum(self.bit_widths)) and all(b <= 1 for b in bits),
                 "expected the indicated number of clarification bits")
        stream = iter(bits)
        answer = {}
        for j, width in zip(self.questions, self.bit_widths, strict=True):
            index = sum(next(stream) << t for t in range(width))
            _require(index < len(self._possible[j]), "out-of-range orientation")
            answer[j] = index
        return BatchPolicy(self, answer)

    def bounds(self) -> tuple[dict[int, Value], dict[int, Value]]:
        """Outer bounds on every first purchase, using no orientation bits.

        Optimize with the least and most productive feasible continuation
        at each final choice separately. The extrema need not be jointly
        attainable. Value uses negative purchase count to break ties.
        """
        return BatchPolicy(self, {}, min).q(), BatchPolicy(self, {}, max).q()


class BatchPolicy:
    """Exact planner with a fixed horizon. Ask a separate reader for the verdict."""

    def __init__(self, decoder, orientation, extremum=None):
        self._book = decoder
        self._bits = orientation
        self._extreme = extremum
        self._best = cache(self._value)

    def _state(self, history):
        ordered = sorted(_measurements(history, self._book.width))
        j = tuple(i for i, _ in ordered)
        x = sum(b << i for i, (_, b) in enumerate(ordered))
        _require(len(j) <= self._book.budget, "too many measurements")
        if len(j) < self._book.budget:
            _require(self._book._mass[j][x], "empty observation")
        return j, x

    def _terminal(self, batch, first, second):
        options = self._book._possible[batch]
        if self._extreme is not None:
            return self._extreme(row[first] + row[second] for row in options)
        row = options[self._bits.get(batch, 0)]
        return row[first] + row[second]

    def _force(self, j, x, test):
        ext = tuple(sorted((*j, test)))
        p = ext.index(test)
        first, second = _insert(x, p), _insert(x, p, 1)
        cost = self._book._mass[j][x]
        if len(ext) == self._book.budget:
            return Value(self._terminal(ext, first, second), -cost)
        return self._best(ext, first) + self._best(ext, second) + Value(0, -cost)

    def _choices(self, j, x):
        return {t: self._force(j, x, t) for t in range(self._book.width) if t not in j}

    def _value(self, j, x):
        n = self._book._mass[j][x]
        if n <= 1:
            return Value(n, 0)
        if self._extreme is not None and len(j) == self._book.budget-1:
            if self._book.width == self._book.budget + 1 and n == 4:
                return Value(0, 0)
        if self._extreme is not None and len(j) == self._book.budget-1 and n <= 3:
            # Every distinct pair is separable. Some split isolates one of
            # three distinct words. The oracle can always choose such a test.
            return Value(2 if n == 2 else 1, -n)
        return max(Value(0, 0), *self._choices(j, x).values())

    def value(self, history: History = ()) -> Value:
        """Value on a feasible history. Use a separate reader for terminal reports."""
        j, x = self._state(history)
        if len(j) == self._book.budget:
            if self._book.width == self._book.budget:
                return Value(1, 0)
            options = self._book._possible[j]
            if j not in self._bits and len({row[x] for row in options}) > 1:
                raise ValueError("terminal verdict needs the instrument's reader")
            return Value(options[self._bits.get(j, 0)][x], 0)
        return self._best(j, x)

    def q(self, history: History = ()) -> dict[int, Value]:
        """Values for all unused tests, even if the next answer is certain."""
        j, x = self._state(history)
        return {} if len(j) == self._book.budget else self._choices(j, x)

    def choose(self, history: History = ()) -> int | None:
        j, x = self._state(history)
        if len(j) == self._book.budget:
            return None
        best = self._best(j, x)
        if best.neg_cost == 0:
            return None
        return next(t for t, v in self._choices(j, x).items() if v == best)
