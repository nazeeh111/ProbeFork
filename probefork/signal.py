"""A single noisy answer about the last measurement.

The controller may receive a flip-corrupted or erased answer to a
publicly chosen question. That question asks whether one particular
test could leave a singleton. A trusted reader grades the actual menu.
The answer is never treated as a physical reading in the final proof.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from itertools import combinations
from random import Random

from .core import History, Table, _index, _measurements
from .feedback import FeedbackEpisode, ForecastInstrument
from .oracle import Value


@dataclass(frozen=True)
class Signal:
    """Strength is total variation, an exact rational between zero and one."""

    strength: Fraction = Fraction(1, 2)
    channel: str = "flip"

    def __post_init__(self):
        if type(self.strength) not in (int, Fraction) or not 0 <= self.strength <= 1:
            raise ValueError("strength must be an integer or Fraction in [0, 1]")
        if self.channel not in ("flip", "erase"):
            raise ValueError("choose flip or erase")
        object.__setattr__(self, "strength", Fraction(self.strength))

    @property
    def certain(self):
        """Probability mass where a truthful signal rules out the other answer."""
        if self.channel == "erase":
            return self.strength
        return Fraction(self.strength == 1)

    def draw(self, answer: int, seed: int | None = None) -> int | None:
        if not _index(answer, 2):
            raise ValueError("expected a bit")
        p, d = self.strength.as_integer_ratio()
        rng = Random(seed)
        if self.channel == "erase":
            return answer if rng.randrange(d) < p else None
        return answer if rng.randrange(2*d) < d + p else 1 - answer


@dataclass(frozen=True)
class SignalValue:
    """Expected totals over every arm and name, averaging the signal noise."""

    solved: Fraction
    purchases: Fraction


@dataclass(frozen=True, order=True)
class Segment:
    """A prefix with value raw + strength * gain on [start, stop]."""

    start: Fraction
    stop: Fraction
    raw: int
    gain: int


def envelope(lines):
    """Maximize exact affine functions over [0, 1]. Omit point-only ties."""
    best = {}
    for r, s in lines:
        if s not in best or r > best[s]:
            best[s] = r
    pieces = []
    for s, r in best.items():
        left, right = Fraction(0), Fraction(1)
        for t, q in best.items():
            if s > t:
                left = max(left, Fraction(q - r, s - t))
            if s < t:
                right = min(right, Fraction(r - q, t - s))
        if left < right:
            pieces.append(Segment(left, right, r, s))
    return tuple(sorted(pieces))


def _check(left, right, budget):
    if (left.n, left.m) != (right.n, right.m) or any(
        len(t.blocks) != t.n for t in (left, right)
    ):
        raise ValueError("expected equal shape and distinct full words on each menu")
    if type(budget) is not int or not 1 <= budget <= left.m:
        raise ValueError("expected a positive feasible budget")
    a, b = (tuple(sum(bit << j for j, bit in enumerate(row)) for row in t.rows())
            for t in (left, right))
    # Every shorter projection is a marginal of one of these.
    for subset in combinations(range(left.m), budget - 1):
        mask = sum(1 << j for j in subset)
        if Counter(z & mask for z in a) != Counter(z & mask for z in b):
            raise ValueError("unequal reading laws before the last decision")


@dataclass(frozen=True)
class _Last:
    common: int | None
    a: int | None
    b: int | None
    n: int

    @property
    def question(self):
        if self.common is not None:
            return None
        return self.a if self.a is not None else self.b

    def coefficients(self):
        # (raw successes, additional successes, charges, avoidable charges)
        if self.n <= 1:
            return 2*self.n, 0, 0, 0
        d = 2 if self.n == 2 else 1
        if self.common is not None:
            return 2*d, 0, 2*self.n, 0
        if self.a is not None and self.b is not None:
            return d, d, 2*self.n, 0
        if self.a is not None or self.b is not None:
            return d, 0, 2*self.n, self.n
        return 0, 0, 0, 0

    def choose(self, answer, signal):
        if self.question is None:
            return self.common
        if self.a is not None and self.b is not None:
            return self.b if answer == 0 else self.a
        # With a noisy full-support bit, giving up costs expected successes.
        if answer == 0 and (signal.channel == "erase" or signal.strength == 1):
            return None
        return self.question


class SignalOracle:
    """Exact count curve and cost-aware decision rules on two finite menus."""

    def __init__(self, left: Table, right: Table, budget: int):
        _check(left, right, budget)
        self.left, self.right, self.budget = left, right, budget
        self._lines = cache(self._prefixes)
        self._best = lru_cache(maxsize=70000)(self._solve)
        self._last = cache(self._final)

    def _final(self, x, y):
        n = x.bit_count()
        if n != y.bit_count():
            raise ValueError("unequal populations before disclosure")
        if n <= 1:
            return _Last(None, None, None, n)

        def productive(t, s):
            return {
                j for j, c in enumerate(t.columns)
                if (s & c).bit_count() in (1, n - 1)
            }

        a, b = productive(self.left, x), productive(self.right, y)
        return _Last(min(a & b, default=None), min(a, default=None), min(b, default=None), n)

    def _children(self, x, y):
        for j, (a, b) in enumerate(zip(self.left.columns, self.right.columns, strict=True)):
            u = a & x
            if 0 < u < x:
                v = b & y
                yield j, (x ^ u, y ^ v), (u, v)

    def _prefixes(self, x, y, h):
        n = x.bit_count()
        if h == 1 or n <= 1:
            r, s, _, _ = self._last(x, y).coefficients()
            return ((r, s),)
        lines = set()
        for _, low, high in self._children(x, y):
            for a, b in self._lines(*low, h - 1):
                for c, d in self._lines(*high, h - 1):
                    lines.add((a + c, b + d))
        return tuple((s.raw, s.gain) for s in envelope(lines))

    def curve(self):
        return envelope(self._lines(self.left.full, self.right.full, self.budget))

    def _options(self, x, y, h, signal):
        # Clear the common denominator before comparing exact counts.
        p, d = signal.strength.as_integer_ratio()
        if h == 1 or x.bit_count() <= 1:
            raw, delta, cost, saving = self._last(x, y).coefficients()
            freed = int(signal.certain * d) * saving
            yield None, Value(raw * d + p * delta, freed - cost * d)
            return
        yield None, Value(0, 0)
        for j, low, high in self._children(x, y):
            a, b = self._best(*low, h - 1, signal), self._best(*high, h - 1, signal)
            yield j, Value(a.solved + b.solved, a.neg_cost + b.neg_cost - 2*x.bit_count()*d)

    def _solve(self, x, y, h, signal):
        return max(val for _, val in self._options(x, y, h, signal))

    def value(self, signal: Signal) -> SignalValue:
        """Optimal expected success, then fewest expected tests at this strength."""
        d = signal.strength.denominator
        v = self._best(self.left.full, self.right.full, self.budget, signal)
        return SignalValue(Fraction(v.solved, d), Fraction(-v.neg_cost, d))

    def _state(self, history):
        path = tuple(_measurements(history, self.left.m))
        if len(path) >= self.budget:
            raise ValueError("budget exhausted")
        return self.left.survivors(path), self.right.survivors(path), self.budget - len(path)

    def question(self, history: History):
        """The test to ask about, or None when a bit would be unnecessary."""
        x, y, h = self._state(history)
        return self._last(x, y).question if h == 1 else None

    def choose(self, history: History, signal: Signal, answer: int | None = None):
        x, y, h = self._state(history)
        if h == 1:
            last = self._last(x, y)
            if last.question is None:
                if answer is not None:
                    raise ValueError("no question was asked")
            elif answer is None:
                if signal.channel == "flip" or signal.strength == 1:
                    raise ValueError("missing answer")
            elif not _index(answer, 2):
                raise ValueError("invalid answer")
            elif signal.channel == "erase" and not signal.strength:
                raise ValueError("a zero-strength erasure channel always erases")
            return last.choose(answer, signal)
        if answer is not None:
            raise ValueError("premature signal")
        best = self._best(x, y, h, signal)
        return next(j for j, val in self._options(x, y, h, signal) if val == best)


@lru_cache(maxsize=8)
def _planner(order, guarded):
    a, b = (ForecastInstrument(order, arm, guarded).explicit() for arm in ("left", "right"))
    return SignalOracle(a, b, order + 1)


def signal_curve(order, *, guarded=True):
    """All pieces of the optimal pooled success curve for the forecast family."""
    ForecastInstrument(order, guarded=guarded)
    k = min(order, 6)
    extra = ((1 << (order - k)) - 1) << (k + 1)
    return tuple(
        Segment(t.start, t.stop, t.raw + extra, t.gain + extra)
        for t in _planner(k, guarded).curve()
    )


def signal_value(order, signal: Signal, *, guarded=True):
    """Maximum count, then minimum cost under the prescribed context prefix."""
    model = ForecastInstrument(order, guarded=guarded)
    k = min(order, 6)
    prefix = order - k
    active = _planner(k, guarded).value(signal)
    if not prefix:
        return active
    other = _planner(k, False).value(signal)
    repeats = (1 << prefix) - 1
    return SignalValue(
        active.solved + repeats * other.solved,
        2 * model.n * prefix + active.purchases + repeats * other.purchases,
    )


@dataclass(frozen=True)
class SignalObservation:
    """Agent view. The question index is public, the reply can be erased."""

    order: int
    guarded: bool
    signal: Signal
    history: History
    question: int | None
    answer: int | None

    @property
    def remaining(self):
        return self.order + 1 - len(self.history)


def question(order, guarded, history):
    """Select a test to ask about without access to the hidden setting."""
    a, b = (ForecastInstrument(order, arm, guarded) for arm in ("left", "right"))
    history = tuple(_measurements(history, a.m))
    if len(history) != order or a.count(history) <= 1:
        return None
    sets = [
        {j for j, sizes in m.branches(history).items() if 1 in sizes}
        for m in (a, b)
    ]
    if sets[0] & sets[1]:
        return None
    return min(sets[0] or sets[1], default=None)


class SignalEpisode:
    """One optional noisy bit before the final purchase, with no free retries."""

    def __init__(self, device, name, *, signal=Signal(), seed=None, grating=False):
        if type(signal) is not Signal or (seed is not None and type(seed) is not int):
            raise ValueError("invalid signal or random seed")
        if type(device) is not ForecastInstrument or device.family != "routing":
            raise ValueError("noisy disclosure requires the routing family")
        self._trial = FeedbackEpisode(device, name, view="raw", grating=grating)
        self._device = device
        self._seed = seed
        self._signal = signal
        self._question = self._answer = None

    def observe(self) -> SignalObservation:
        o = self._trial.observe()
        return SignalObservation(
            o.order, o.guarded, self._signal, o.history, self._question, self._answer
        )

    def step(self, action):
        result = self._trial.step(action)
        self._question = self._answer = None
        if result is None:
            o = self._trial.observe()
            if o.remaining == 1:
                j = question(o.order, o.guarded, o.history)
                if j is not None:
                    bit = int(1 in self._device.branches(o.history)[j])
                    self._question, self._answer = j, self._signal.draw(bit, self._seed)
        return result


def signal_action(obs: SignalObservation):
    """Best count on the family. For large orders buy the common prefix first."""
    model = ForecastInstrument(obs.order, guarded=obs.guarded)
    hist = tuple(_measurements(obs.history, model.m))
    if type(obs.signal) is not Signal or obs.remaining < 0:
        raise ValueError("invalid signal observation")
    if obs.remaining != 1 and (obs.question is not None or obs.answer is not None):
        raise ValueError("the signal is available only at the final decision")
    if obs.question is not None and not _index(obs.question, model.m):
        raise ValueError("invalid signal question")
    if not obs.remaining:
        return None
    prefix = tuple(range(5, obs.order - 1))
    if tuple(j for j, _ in hist[:len(prefix)]) != prefix[:len(hist)]:
        raise ValueError("history does not follow the common context prefix")
    if len(hist) < len(prefix):
        return prefix[len(hist)]
    q = sum(bit for _, bit in hist[:len(prefix)])
    k = min(obs.order, 6)
    guarded = obs.guarded and not q
    tests = (
        tuple(range(k - 1))
        + tuple(range(obs.order - 1, obs.order + 1 + 2 * guarded))
        + (model.e,)
    )
    rest = tuple(
        (tests.index(j), y ^ ((q & 1) if j == model.e else 0))
        for j, y in hist[len(prefix):]
    )
    planner = _planner(k, guarded)
    ask = planner.question(rest)
    if (None if ask is None else tests[ask]) != obs.question:
        raise ValueError("wrong signal question")
    move = planner.choose(rest, obs.signal, obs.answer)
    return tests[move] if move is not None else None
