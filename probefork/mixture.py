"""A matched diagnosis problem with a Hamming-weight threshold.

The low-weight slice is the 30-row ratio pair. In the high-weight slice
only six candidates are possible. A third slice protects agreement on
the identities certified by every fixed batch. See docs/mixture.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from math import comb

from .core import History, Table, _index, _measurements
from .implicit import Arm, Implicit, ImplicitObservation, ImplicitReport
from .oracle import Value
from .selector import Selector

_BITS = 5
_SITES = (1 << (1 << _BITS)) - 1
_COLS = tuple(
    sum(1 << site for site in range(1 << _BITS) if site >> j & 1)
    for j in range(_BITS)
)


def _set(*positions):
    return sum(1 << j for j in positions)


# Site numbers are ordinary five-bit readings, least significant first.
# These masks index sites, not rows. A doubleton admits both e readings.
_ZERO = _set(7, 31)
_ONE = _set(15, 23)
_CHANGED = _set(3, 5, 14, 21, 22, 29, 30)
_UNCHANGED = _set(2, 4, 17, 26, 28)
_NEIGHBORS = _set(*(8 * i + j for i in range(4) for j in (3, 5, 6)))


@dataclass(frozen=True)
class Residual:
    """A conditional table, with local positions mapped back to real experiments.

    Row r names the original candidate names[r]. Test j is the original
    measurement tests[j], with its answer XOR flips[j]. The optional
    detector is normalized by the parity of previously measured tag bits.
    """

    table: Table
    names: tuple[int, ...]
    tests: tuple[int, ...]
    flips: tuple[int, ...]

    def live(self, tail: History = ()) -> int:
        """Surviving local rows after additional original-device readings."""
        local = []
        for test, bit in _measurements(tail, max(self.tests, default=-1) + 1):
            j = self.tests.index(test)
            local.append((j, bit ^ self.flips[j]))
        return self.table.survivors(local)


@dataclass(frozen=True)
class Mixture(Implicit):
    """A public implicit instrument of order k, with k-2 exchangeable bits.

    Names are full left-instrument readings. Both upgrades have distinct
    words. Removing the last test leaves genuine two-name ambiguities.
    """

    order: int = 8
    arm: Arm = "left"
    threshold: int | None = None
    compact: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.threshold is None:
            object.__setattr__(self, "threshold", self.shares // 2)
        if not _index(self.threshold, self.shares + 1):
            raise ValueError("threshold must be an integer from 0 through order - 2")
        if type(self.compact) is not bool:
            raise ValueError("compact must be boolean")

    @property
    def shares(self):
        return self.order - 2

    @property
    def n(self):
        return self.count()

    def residual(self, history: History = (), *, limit: int = 512) -> Residual:
        """Expose all remaining predictions after a history, refusing oversized tables."""
        if type(limit) is not int or limit < 1:
            raise ValueError("positive integer expansion limit required")
        history = tuple(_measurements(history, self.m))
        mask, bits = self._pattern(history)
        n = self._count(mask, bits)
        if not n:
            raise ValueError("inconsistent transcript")
        if n > limit:
            raise ValueError("too many survivors to expand at the specified limit")
        names = tuple(self.unrank(i, history) for i in range(n))
        words = tuple(self.word(name) for name in names)
        tests = tuple(j for j in range(self.m) if not mask >> j & 1)
        parity = ((bits & ((1 << self.e) - 1)) >> _BITS).bit_count() & 1
        flips = tuple(parity if j == self.e else 0 for j in tests)
        cols = tuple(
            sum((((word >> j) & 1) ^ flip) << i for i, word in enumerate(words))
            for j, flip in zip(tests, flips, strict=True)
        )
        return Residual(Table(n, cols), names, tests, flips)

    def _sites(self, weight):
        """Unmasked left-zero, left-one and changed supports at fixed weight."""
        if weight < self.threshold:
            both = _CHANGED | _UNCHANGED
            return both | _ZERO | _set(24), both | _ONE | _set(0), _CHANGED | _ZERO | _ONE
        if weight == self.threshold:
            guards = _CHANGED if self.compact else _NEIGHBORS
            both = guards | _set(0, 24)
            return both | _ZERO, both | _ONE, guards | _ZERO | _ONE
        return _ZERO | _set(0), _ONE | _set(0), _ZERO | _ONE | _set(0)

    def contains(self, name: int):
        if not _index(name, 1 << (self.e + 1)):
            return False
        site = name & 31
        weight = ((name >> _BITS) & ((1 << self.shares) - 1)).bit_count()
        original = (name >> self.e) ^ (weight & 1)
        return bool(self._sites(weight)[original] >> site & 1)

    def _changes_at(self, ordinary):
        weight = (ordinary >> _BITS).bit_count()
        return bool(self._sites(weight)[2] >> (ordinary & 31) & 1)

    def _state(self, mask, bits):
        # No future distinction depends on the order or identities of the
        # measured share bits, just the count of ones and number still free.
        z = (1 << self.shares) - 1
        known = ((mask >> _BITS) & z).bit_count()
        ones = ((bits >> _BITS) & z).bit_count()
        e = (bits >> self.e) if mask >> self.e else -1
        sites = _SITES
        for j, col in enumerate(_COLS):
            if mask >> j & 1:
                sites &= col if bits >> j & 1 else ~col
        return sites, self.shares - known, ones, e

    @lru_cache(maxsize=8192)
    def _weights(self, free, ones, e):
        # Multiplicity counts full distinct tag words, including permutations.
        totals = {}
        for r in range(free + 1):
            w = ones + r
            a, b, changed = self._sites(w)
            if e == -1:
                active = (a, b) if self.arm != "base" else (a | b, a & b)
            else:
                value = e ^ (w & 1)
                main, other = (b, a) if value else (a, b)
                if self.arm == "right":
                    main = (main & ~changed) | (other & changed)
                active = (main,)
            n = comb(free, r)
            for positions in active:
                totals[positions] = totals.get(positions, 0) + n
        return tuple(totals.items())

    def _size(self, sites, free, ones, e):
        return sum((sites & mask).bit_count() * n for mask, n in self._weights(free, ones, e))

    def _count(self, mask, bits):
        return self._size(*self._state(mask, bits))

    def _tied(self, sites, free, ones):
        """At size two in the base menu, is there a live doubled ordinary site?"""
        for w in range(ones, ones + free + 1):
            a, b, _ = self._sites(w)
            if sites & a & b:
                return True
        return False


class MixtureSelector:
    """Hand off from a fixed tag prefix to the packaged circuit-trained selector.

    The selector works on a conditional table of at most 256 rows and nine
    tests. This portable policy follows the original deadline (order + 1).
    It uses Python floats and a lowest-index tie break. See docs/mixture.md
    for the full experimental comparison with randomized ties.
    """

    def __init__(self, instrument: Mixture):
        if type(instrument) is not Mixture:
            raise ValueError("expected a Mixture instrument")
        self.instrument = instrument
        self.prefix = tuple(range(_BITS, _BITS + max(0, instrument.shares - 3)))
        self._policy = lru_cache(maxsize=8)(self._build)

    def _build(self, prefix):
        small = self.instrument.residual(prefix)
        return small, Selector(small.table)

    def __call__(self, obs: ImplicitObservation) -> int | ImplicitReport:
        m = self.instrument
        if obs.instrument != m:
            raise ValueError("observation belongs to a different instrument")
        history = tuple(_measurements(obs.history, m.m))
        if type(obs.remaining) is not int or obs.remaining < 0:
            raise ValueError("invalid remaining budget")
        if obs.remaining + len(history) != m.order + 1:
            raise ValueError("the learned policy requires budget order + 1")
        n = len(self.prefix)
        if tuple(j for j, _ in history[:n]) != self.prefix[:len(history)]:
            raise ValueError("history does not follow the common prefix")
        if len(history) < n:
            return self.prefix[len(history)]
        small, agent = self._policy(history[:n])
        live = small.live(history[n:])
        move = agent.choose(live, obs.remaining)
        return m.prove(history) if move is None else small.tests[move]


class MixturePlanner:
    """Exact adaptive count, then minimum total number of measurements.

    The solver treats free share positions interchangeably. It never merges
    their underlying hidden assignments into a single diagnosis. At most
    five ordinary bits, the counts of free and positive shares, the optional
    reading and the remaining budget are needed. No candidate table is built.
    """

    def __init__(self, instrument: Mixture):
        if type(instrument) is not Mixture:
            raise ValueError("expected a Mixture instrument")
        self.instrument = instrument
        self._best = cache(self._solve)

    def _start(self, history, budget):
        m = self.instrument
        if type(budget) is not int or budget < 0:
            raise ValueError("nonnegative remaining budget required")
        mask, bits = m._pattern(history)
        state = m._state(mask, bits)
        if not m._size(*state):
            raise ValueError("inconsistent transcript")
        return state, mask, min(budget, m.m - mask.bit_count())

    def _children(self, sites, free, ones, e):
        if free:
            yield _BITS, (sites, free - 1, ones, e), (sites, free - 1, ones + 1, e)
        if e == -1 and self.instrument.arm != "base":
            yield self.instrument.e, (sites, free, ones, 0), (sites, free, ones, 1)
        for j, col in enumerate(_COLS):
            yield j, (sites & ~col, free, ones, e), (sites & col, free, ones, e)

    def _buy(self, a, b, left, size):
        x = self._best(*a, left - 1)
        y = self._best(*b, left - 1)
        return Value(x.solved + y.solved, x.neg_cost + y.neg_cost - size)

    def _solve(self, sites, free, ones, e, left):
        m = self.instrument
        size = m._size(sites, free, ones, e)
        if size < 2 or (size == 2 and m.arm == "base" and m._tied(sites, free, ones)):
            return Value(size, 0)
        if not left:
            return Value(0, 0)
        if size == 2:
            return Value(2, -2)
        result = Value(0, 0)
        for _, a, b in self._children(sites, free, ones, e):
            if a[0] == 0 or b[0] == 0 or m._size(*a) in (0, size):
                continue
            result = max(result, self._buy(a, b, left, size))
        return result

    @property
    def states(self):
        """Number of distinct conditional states cached by this planner."""
        return self._best.cache_info().currsize

    def value(self, budget: int, history: History = ()) -> Value:
        """Optimal value with this many purchases remaining after history."""
        state, _, left = self._start(history, budget)
        return self._best(*state, left)

    def _prefix(self, mask, free, left):
        # A padded policy using this many distinct actions must query at
        # least this many of the unmeasured, interchangeable share bits.
        permanent = self.instrument.m - mask.bit_count() - free
        return max(0, left - permanent)

    def maximum(self, budget: int, history: History = ()) -> int:
        """Optimal count without optimizing the secondary measurement cost.

        Front-load a common prefix of tags. For the recommended budget this
        leaves at most three free tags at the root. The only distinct local
        thresholds are 0 through 3 and the two pure cases. See the proof in
        paper/mixture.tex. This formula works at partial histories too.
        """
        state, mask, left = self._start(history, budget)
        sites, free, ones, e = state
        first = self._prefix(mask, free, left)
        rest = free - first
        totals = {}
        count = 0
        for seen in range(first + 1):
            positives = ones + seen
            relative = self.instrument.threshold - positives
            region = min(rest + 1, max(-1, relative))
            # If e is unobserved, reversing its two labels cannot change
            # the optimum. Otherwise preserve its adjusted value.
            orientation = -1 if e == -1 else e ^ (positives & 1)
            key = region, orientation
            if key not in totals:
                totals[key] = self._best(sites, rest, positives, e, left - first).solved
            count += comb(first, seen) * totals[key]
        return count

    def prefix_action(self, obs: ImplicitObservation) -> int | ImplicitReport:
        """A count-optimal policy. It need not minimize purchases among optima."""
        m = self.instrument
        if obs.instrument != m:
            raise ValueError("observation belongs to a different instrument")
        state, mask, left = self._start(obs.history, obs.remaining)
        sites, free, ones, _ = state
        n = m._size(*state)
        if n == 1 or (n == 2 and m.arm == "base" and m._tied(sites, free, ones)):
            return m.prove(obs.history)
        if self._prefix(mask, free, left):
            return next(j for j in range(_BITS, m.e) if not mask >> j & 1)
        return self.act(obs)

    def q(self, budget: int, history: History = ()) -> dict[int, Value]:
        """Values when each unused test is required next, including its cost."""
        state, mask, left = self._start(history, budget)
        if not left:
            return {}
        m = self.instrument
        n = m._size(*state)
        out = {}
        for j, a, b in self._children(*state):
            if j == _BITS:
                value = self._buy(a, b, left, n)
                for index in range(_BITS, m.e):
                    if not mask >> index & 1:
                        out[index] = value
            elif not mask >> j & 1:
                out[j] = self._buy(a, b, left, n)
        return dict(sorted(out.items()))

    def act(self, obs: ImplicitObservation) -> int | ImplicitReport:
        """Select the first maximizing test, or submit at a terminal state."""
        m = self.instrument
        if obs.instrument != m:
            raise ValueError("observation belongs to a different instrument")
        transcript = tuple(_measurements(obs.history, m.m))
        value = self.value(obs.remaining, transcript)
        if value.neg_cost == 0:
            return m.prove(transcript)
        options = self.q(obs.remaining, transcript)
        return next(j for j, v in options.items() if v == value)
