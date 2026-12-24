"""What can raw measurements of other specimens tell us about an instrument?

The same unknown arm is used for all draws. Every specimen is independent and
uniform. A calibration observation consists only of chosen test indices and
readings. No forecasts, terminal classes or implicit stop signals are given.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import gcd

from .core import History, _measurements
from .implicit import Implicit, start_counts


@dataclass(frozen=True)
class CalibrationValue:
    """Exact Bayes arm error, resulting loss of diagnosis rate and final success."""

    error: Fraction
    regret: Fraction
    success: Fraction


def _options(order, budget):
    cfg = start_counts(order)
    if type(budget) is not int or not 0 <= budget <= cfg["tests"]:
        raise ValueError("calibration budget must be between zero and the menu width")
    return tuple(combinations(range(3), max(0, budget - order - 1)))


def _compatible(model, y):
    """Common low words f != 111 for the high bits y (including the optional test)."""
    return tuple(f for f in range(7) if model.contains((y << 3) | f))


def _count(common, flags):
    mask = sum(1 << i for i in flags)
    return sum((f & mask) == mask for f in common)


def _best_flags(common, choices):
    return min(choices, key=lambda subset: _count(common, subset))


def calibration_tests(order: int, budget: int, history: History = ()) -> tuple[int, ...]:
    """Remaining plan on a raw calibration specimen, up to the next decision.

    Read all available high bits first (at most k+1). Then choose the extra
    flags using those answers. Calling again with the enlarged transcript
    gives the rest of the plan. Empty means the specimen is finished.
    """
    choices = _options(order, budget)
    model = Implicit(order, "left")
    transcript = tuple(_measurements(history, model.m))
    if len(transcript) > budget:
        raise ValueError("history over budget")
    if not model.count(transcript) and not Implicit(order, "right").count(transcript):
        raise ValueError("inconsistent calibration history")
    high = tuple(range(3, 3 + min(budget, order + 1)))
    seen = tuple(j for j, _ in transcript)
    if seen[: len(high)] != high[: len(seen)]:
        raise ValueError("unexpected high tests")
    if len(seen) < len(high):
        return high[len(seen) :]
    y = sum(bit << (j - 3) for j, bit in transcript[: len(high)])
    plan = high + _best_flags(_compatible(model, y), choices)
    if seen != plan[: len(seen)]:
        raise ValueError("unexpected flags")
    return plan[len(seen) :]


@lru_cache(maxsize=12)
def _exception_counts(order):
    """Joint frequencies of inherited flags and sign among exceptional high words."""
    model = Implicit(order, "left")
    special = set(range(8))
    special.update(site >> 3 for site in model._layout.holes)
    bins = Counter()
    for value in special:
        for e in (0, 1):
            y = value | (e << order)
            bins[_compatible(model, y), y.bit_count() & 1] += 1
    return len(special), tuple(bins.items())


def calibration_channel(
    order: int, budget: int, *, flags: tuple[int, ...] | None = None
) -> tuple[tuple[int, int], ...]:
    """Compressed observation counts (left, right), each column summing to N.

    By default this is the most informative adaptive raw calibration. Supply
    a prescribed subset of flags (indices 0,1,2) for the fixed-batch control.
    For b <= k all legal procedures give no information and are pooled.
    """
    options = _options(order, budget)
    model = Implicit(order, "left")
    if flags is not None:
        if (
            type(flags) is not tuple
            or any(type(x) is not int for x in flags)
            or tuple(sorted(flags)) not in options
        ):
            raise ValueError("invalid fixed flag set")
        options = (flags,)
    if budget <= order:
        return ((model.n, model.n),)

    # Only seed sites and deleted faces can depart from the complete background.
    special, counts = _exception_counts(order)
    ordinary = (1 << order) - special
    c = (1 << (3 - len(options[0]))) - 1
    bins = Counter({(c + 1, c): ordinary, (c, c + 1): ordinary})
    for (common, right), weight in counts:
        residue = min(_count(common, subset) for subset in options)
        bins[residue + 1 - right, residue + right] += weight
    out = [(a * n, b * n) for (a, b), n in sorted(bins.items()) if n]
    failure = model.n - sum(a for a, _ in out)
    if failure < 0 or failure != model.n - sum(b for _, b in out):
        raise ArithmeticError("invalid calibration channel")
    if failure:
        out.append((failure, failure))
    return tuple(out)


def _error(channels, n, trials, left, right, *, committed=False):
    """Exact backward induction over prior odds. Future fixed batches can adapt."""
    choices = tuple(channels)

    @lru_cache(maxsize=None)
    def costs(r, a, b, plan):
        if not r:
            return min(a, b)
        return min(
            sum(recur(r - 1, a * x, b * y, plan[1:]) for x, y in channel)
            for channel in ((choices[plan[0]],) if plan else choices)
        )

    def recur(r, a, b, plan):
        if not a or not b:
            return 0
        scale = gcd(a, b)
        return scale * costs(r, a // scale, b // scale, plan)

    try:
        # Independent product channels commute when policies cannot use feedback.
        plans = combinations_with_replacement(range(len(choices)), trials) if committed else [()]
        numerator = min(recur(trials, left, right, plan) for plan in plans)
        return Fraction(numerator, (left + right) * n**trials)
    finally:
        costs.cache_clear()


def calibration_value(
    order: int, budget: int, trials: int, *, mode: str = "adaptive", prior=(1, 1)
) -> CalibrationValue:
    """Optimal final diagnosis after raw or forecast-assisted calibration.

    Use nonnegative integer prior weights for A and B. In 'batch' mode tests
    within each specimen are fixed but later batches may use previous results.
    'precommitted' fixes all batches before the first specimen is seen.
    The 'forecast' mode supplies exact next-test counts even after the last
    purchase. The final diagnostic specimen always has budget k+1.
    """
    options = _options(order, budget)
    if type(trials) is not int or trials < 0:
        raise ValueError("expected a nonnegative number of specimens")
    if mode not in ("adaptive", "batch", "precommitted", "forecast"):
        raise ValueError("unknown experiment")
    if (
        type(prior) is not tuple
        or len(prior) != 2
        or any(type(x) is not int or x < 0 for x in prior)
        or not sum(prior)
    ):
        raise ValueError("provide a pair of nonnegative integer weights with positive sum")
    cfg = start_counts(order)
    n = cfg["rows"]
    a, b = prior
    known = Fraction(a * cfg["left"] + b * cfg["right"], n * (a + b))
    error = Fraction(min(a, b), a + b)
    if trials and error:
        if mode == "forecast":
            if budget >= order:
                error = Fraction()
        elif budget == order + 4:
            error *= Fraction(n - (1 << order), n) ** trials
        elif budget > order:
            flags = (None,) if mode == "adaptive" else options
            channels = {calibration_channel(order, budget, flags=f) for f in flags}
            error = _error(channels, n, trials, a, b, committed=mode == "precommitted")
    return CalibrationValue(error, error / n, known - error / n)


def calibration_guess(order: int, records: tuple[History, ...]) -> str:
    """Maximum-likelihood common tree for a balanced prior, breaking ties to A."""
    left, right = Implicit(order, "left"), Implicit(order, "right")
    a = b = 1
    for readings in records:
        history = tuple(_measurements(readings, left.m))
        a *= left.count(history)
        b *= right.count(history)
    if not (a or b):
        raise ValueError("no single arm can produce these calibration histories")
    return "left" if a >= b else "right"


@dataclass(frozen=True)
class CalibrationObservation:
    """Only readouts and settings. The last transcript is the current specimen."""

    order: int
    budget: int
    trials: int
    histories: tuple[History, ...]

    @property
    def target(self) -> bool:
        return len(self.histories) == self.trials + 1

    @property
    def remaining(self) -> int:
        return (self.order + 1 if self.target else self.budget) - len(self.histories[-1])

    @property
    def available(self) -> tuple[int, ...]:
        if self.remaining <= 0:
            return ()
        used = {j for j, _ in self.histories[-1]}
        return tuple(j for j in range(self.order + 4) if j not in used)


def optimal_calibration_policy(obs: CalibrationObservation) -> int | None:
    """Attain the balanced-prior value without accessing any referee state."""
    from .implicit import shared_start

    history = obs.histories[-1]
    if not obs.remaining:
        return None
    if obs.target:
        guess = calibration_guess(obs.order, obs.histories[:-1])
        return shared_start(obs.order, history, opening=guess)
    return calibration_tests(obs.order, obs.budget, history)[0]


class CalibrationEpisode:
    """An unknown but constant instrument and one fresh draw per specimen.

    Supply names in order, with the diagnostic target last. The referee
    privately runs the exact verifier on the final specimen alone. There
    is no feedback or automatic early stopping on resolution during trials.
    """

    def __init__(self, instrument: Implicit, names: tuple[int, ...], budget: int, *, grating=False):
        from .implicit import ImplicitEpisode

        if type(instrument) is not Implicit or instrument.arm not in ("left", "right"):
            raise ValueError("expected a left or right instrument")
        _options(instrument.order, budget)
        if type(names) is not tuple or not names:
            raise ValueError("need at least one specimen")
        self._order, self._budget = instrument.order, budget
        self._trials = len(names) - 1
        self._runs = tuple(
            ImplicitEpisode(
                instrument, name, budget if i < self._trials else self._order + 1, grating=grating
            )
            for i, name in enumerate(names)
        )
        self._stage = 0
        self._done = False
        self._completed = ()

    def observe(self) -> CalibrationObservation:
        current = self._runs[self._stage].observe().history
        return CalibrationObservation(
            self._order, self._budget, self._trials, self._completed + (current,)
        )

    def step(self, action: int | None):
        """Buy one reading, or finish this specimen with None.

        Return (report, result) at the very end. Otherwise return None.
        Exhausting a specimen's budget automatically finishes that stage.
        """
        if self._done:
            raise RuntimeError("experiment already submitted")
        current = self._runs[self._stage]
        if action is not None and current.measure(action).remaining:
            return None
        obs = current.observe()
        if self._stage < self._trials:
            self._completed += (obs.history,)
            self._stage += 1
            return None
        self._done = True
        report = obs.instrument.prove(obs.history)
        return report, current.submit(report)
