"""Measure the value of next-answer counts under a hidden instrument.

The experimenter knows two possible menus. A trusted reader knows the
actual menu, and checks for a unique name on stopping. The controller
receives raw readings, a mask of informative tests, conditional
answer counts or the instrument setting.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from math import comb

from .core import History, Table, _index, _measurements
from .disclosure import DisclosureDesign
from .implicit import Arm, Implicit, ImplicitEpisode, _pack_columns
from .oracle import Value

VIEWS = ("raw", "mask", "counts", "known")
FAMILIES = ("routing", "balance")


class FeedbackOracle:
    """Exact successes and minimum purchases across two equally likely menus.

    Each arm has the same number of equiprobable names. Complete words
    must be distinct unless classes=True, which also rewards resolving an
    entire indistinguishable class. Mask mode reveals which unused tests
    could split the survivors. Counts mode gives the two branch sizes.
    The policy remembers every disclosure.
    """

    def __init__(self, left: Table, right: Table, *, classes: bool = False):
        if (left.n, left.m) != (right.n, right.m):
            raise ValueError("unaligned populations or menus")
        if type(classes) is not bool:
            raise ValueError("classes must be a boolean")
        if not classes and any(len(t.blocks) != t.n for t in (left, right)):
            raise ValueError("expected distinct full words on each arm")
        self._blocks = tuple(frozenset(t.blocks) for t in (left, right)) if classes else None
        self.tables = left, right
        self.n, self.m = left.n, left.m
        self._best = cache(self._solve)
        self._differs = cache(self._different_forecasts)
        self._masks = cache(self._different_masks)

    def _different_forecasts(self, x, y):
        # Purchased columns are constant with the same answer in both sets.
        return x.bit_count() != y.bit_count() or any(
            (x & a).bit_count() != (y & b).bit_count()
            for a, b in zip(self.tables[0].columns, self.tables[1].columns, strict=True)
        )

    def _different_masks(self, x, y):
        return any(
            (0 < x & a < x) != (0 < y & b < y)
            for a, b in zip(self.tables[0].columns, self.tables[1].columns, strict=True)
        )

    def _options(self, x, y, h, view):
        size = x.bit_count() + y.bit_count()
        if self._blocks is None:
            stop = int(x.bit_count() == 1) + int(y.bit_count() == 1)
        else:
            stop = ((x.bit_count() if x in self._blocks[0] else 0)
                    + (y.bit_count() if y in self._blocks[1] else 0))
        yield None, Value(stop, 0)
        if not h:
            return
        for j, (a, b) in enumerate(zip(self.tables[0].columns, self.tables[1].columns, strict=True)):
            u, v = x & a, y & b
            if (not u and not v) or (u == x and v == y):
                continue
            lo = self._best(x ^ u, y ^ v, h - 1, view)
            hi = self._best(u, v, h - 1, view)
            yield j, Value(lo.solved + hi.solved, lo.neg_cost + hi.neg_cost - size)

    def _separate(self, x, y, h, view):
        return x and y and h and (
            view == "known" or (view == "counts" and self._differs(x, y))
            or (view == "mask" and self._masks(x, y))
        )

    def _solve(self, x, y, h, view):
        if self._separate(x, y, h, view):
            return self._best(x, 0, h, view) + self._best(0, y, h, view)
        return max(v for _, v in self._options(x, y, h, view))

    def value(self, budget: int, view: str = "raw") -> Value:
        """Unnormalized totals across 2*n arm and name pairs."""
        if type(budget) is not int or budget < 0 or view not in VIEWS:
            raise ValueError("invalid budget or view")
        full = (1 << self.n) - 1
        return self._best(full, full, min(budget, self.m), view)

    def choose(self, remaining, history=(), *, view="raw", arms=(True, True)):
        """Choose after filtering the arms using all public signals.

        Pass arms=(True, False) or (False, True) after learning the arm.
        A missing required disclosure causes an error.
        """
        if type(remaining) is not int or remaining < 0 or view not in VIEWS:
            raise ValueError("invalid budget or view")
        if type(arms) is not tuple or len(arms) != 2 or any(type(v) is not bool for v in arms):
            raise ValueError("expected two possible-arm flags")
        history = tuple(_measurements(history, self.m))
        masks = []
        for table, possible in zip(self.tables, arms, strict=True):
            s = table.full if possible else 0
            for j, bit in history:
                s &= table.columns[j] if bit else ~table.columns[j]
            masks.append(s)
        x, y = masks
        if not (x or y):
            raise ValueError("impossible transcript")
        h = min(remaining, self.m - len(history))
        if self._separate(x, y, h, view):
            raise ValueError("a distinguishing observation must first be used")
        best = self._best(x, y, h, view)
        return next(j for j, v in self._options(x, y, h, view) if v == best)


@dataclass(frozen=True)
class ForecastInstrument(Implicit):
    """A context, two payload tests and an optional reference detector.

    In the core the hidden setting reverses a detector. In the routing
    family a mask of informative tests can identify the right test. In
    the balance family, this requires the actual counts. The guarded
    variants add eight names and ordinary tests. No signed permutation
    of tests relates the resulting complete response multisets.
    """

    order: int = 6
    arm: Arm = "left"
    guarded: bool = True
    family: str | DisclosureDesign = "routing"

    def __post_init__(self):
        super().__post_init__()
        if type(self.guarded) is not bool:
            raise ValueError("guarded must be boolean")
        if type(self.family) is DisclosureDesign:
            if (self.order, self.guarded) != (self.family.order, self.family.guarded):
                raise ValueError("order or guard flag disagrees with design")
        elif self.family not in FAMILIES:
            raise ValueError("choose routing or balance")

    @property
    def e(self):
        if self.family != "routing":
            return self.order + 2 + self.guarded
        return self.order + 1 + 2 * self.guarded

    @property
    def n(self):
        if type(self.family) is DisclosureDesign:
            return self.family.n
        return (1 << (self.order + 1 + (self.family == "balance"))) + 8 * self.guarded

    @property
    def _length(self):
        return 1 << (self.order - 1)

    def _payload(self, p, weight=0):
        if type(self.family) is DisclosureDesign:
            single = (5 if p else 6,)
            if weight <= self.family.balance:
                return (*single, 4, 1, 2)
            if weight <= self.family.routing:
                return (*single, 4)
            return single
        # Ordinary bits are x, y, then (only for balance) a low bit of r.
        # Both designs use p = e_A XOR parity(c). In the balance design
        # x and y always split but only one isolates a single candidate.
        if self.family == "balance":
            return (1, 6, 2, 4) if p == 0 else (2, 5, 1, 4)
        return 0, 1 << p

    @lru_cache(maxsize=16)
    def _extra(self):
        if not self.guarded:
            return ()
        unit = self._length
        high = 1 << self.e
        rows = []
        if self.family != "routing":
            for c in (0, 1):
                rows.extend(((c, False), (c | high, False), (c | (8 * unit), False)))
            site = 2 | (9 * unit)
            rows.extend(((site, False), (site | high, False)))
            return tuple(rows)
        for c in (0, 1):
            anchor = c | (4 * unit)
            rows.extend(((anchor, False), (anchor | high, False), (c | (12 * unit), False)))
        offset = 2 | (5 * unit)
        rows.extend(((offset, True), (offset | high, True)))
        return tuple(rows)

    def contains(self, name):
        if not _index(name, 1 << (self.e + 1)):
            return False
        ordinary = name & ((1 << self.e) - 1)
        code, c = divmod(ordinary, self._length)
        p = (name >> self.e) ^ (c.bit_count() & 1)
        return code in self._payload(p, c.bit_count()) or any(v == name for v, _ in self._extra())

    def _changes_at(self, ordinary):
        if self.family != "routing":
            return 1 <= ordinary // self._length <= 6
        return ordinary < 4 * self._length or ordinary == (2 | (5 * self._length))

    def _count(self, mask, bits):
        if type(self.family) is DisclosureDesign:
            total = self.family._core_count(self.arm, mask, bits)
        else:
            total = self._homogeneous(mask, bits)
        for name, changed in self._extra():
            word = name ^ (int(changed and self.arm == "right") << self.e)
            total += int(word & mask == bits)
        return total

    def _homogeneous(self, mask, bits):
        # Every partially observed context has either known parity or
        # exactly half the completions of each parity.
        context = self._length - 1
        free = self.order - 1 - (mask & context).bit_count()
        remainder = mask & ~context & ((1 << self.e) - 1)
        total = 0
        for p in (0, 1):
            for code in self._payload(p):
                if ((code * self._length) ^ bits) & remainder:
                    continue
                if not mask >> self.e:
                    total += 1 << free
                elif free:
                    total += 1 << (free - 1)
                else:
                    response = p ^ ((bits & context).bit_count() & 1) ^ int(self.arm == "right")
                    total += int(response == bits >> self.e)
        return total

    def explicit(self, *, limit=512):
        """Materialize a small menu, with the same name order in both arms."""
        if type(limit) is not int or limit < self.n:
            raise ValueError("too many names to expand at the specified limit")
        words = [self.word(self.unrank(i)) for i in range(self.n)]
        return Table(self.n, _pack_columns(words, self.m))


@dataclass(frozen=True)
class FeedbackObservation:
    """Only the information available before the next choice."""

    order: int
    guarded: bool
    view: str
    history: History
    counts: tuple[tuple[int, int, int], ...] = ()
    arm: Arm | None = None
    family: str | DisclosureDesign = "routing"
    informative: tuple[int, ...] = ()

    @property
    def remaining(self):
        return self.order + 1 - len(self.history)

    @property
    def available(self):
        if self.remaining <= 0:
            return ()
        m = ForecastInstrument(self.order, "left", self.guarded, self.family).m
        used = {j for j, _ in self.history}
        return tuple(j for j in range(m) if j not in used)


def _signals(device, history):
    return tuple((j, a, b) for j, (a, b) in device.branches(history).items())


def _mask(device, history):
    return tuple(j for j, (a, b) in device.branches(history).items() if a and b)


class FeedbackEpisode:
    """One hidden arm, one specimen, no information from the reader before stopping."""

    def __init__(self, device: ForecastInstrument, name: int, *, view="raw", grating=False):
        if type(device) is not ForecastInstrument or device.arm == "base" or view not in VIEWS:
            raise ValueError("expected an upgraded forecast instrument and valid view")
        self._trial = ImplicitEpisode(device, name, grating=grating)
        self.view = view
        self._done = False

    def observe(self) -> FeedbackObservation:
        current = self._trial.observe()
        device = current.instrument
        history = current.history
        counts = ()
        if self.view == "counts" and not self._done:
            counts = _signals(device, history)
        return FeedbackObservation(
            device.order, device.guarded, self.view, history, counts,
            device.arm if self.view == "known" else None, device.family,
            _mask(device, history) if self.view == "mask" and not self._done else (),
        )

    def step(self, test: int | None):
        """Buy an unused test or submit with None. Never signal early resolution."""
        if self._done:
            raise RuntimeError("already submitted")
        if test is not None:
            if self._trial.measure(test).remaining:
                return None
        self._done = True
        final = self._trial.observe()
        proof = final.instrument.prove(final.history)
        return proof, self._trial.submit(proof)


@lru_cache(maxsize=16)
def _oracle(k, guarded, family):
    if type(family) is DisclosureDesign:
        return FeedbackOracle(*family.tables())
    return FeedbackOracle(*(
        ForecastInstrument(k, arm, guarded, family).explicit()
        for arm in ("left", "right")
    ))


def feedback_value(order: int, view: str = "raw", *, guarded=True, family="routing") -> Value:
    """Optimal pooled count and minimum total cost under the common prefix.

    A DisclosureDesign supplies its own context prefix. In the two
    homogeneous families for k > 6, the controller buys bits 5 through
    k-2. This preserves the maximum number certified, but its measurement
    cost may exceed that of an unrestricted count-optimal policy.
    """
    m = ForecastInstrument(order, "left", guarded, family)
    if type(family) is DisclosureDesign:
        first = len(family.prefix)
        total = Value(0, -2 * m.n * first)
        for q in range(first+1):
            local = family.residual(q)
            v = _oracle(local.order, local.guarded, local).value(local.budget, view)
            ways = comb(first, q)
            total += Value(ways * v.solved, ways * v.neg_cost)
        if total.solved != family.successes[view]:
            raise RuntimeError("prefix and analytic disclosure counts disagree")
        return total
    k = min(order, 6)
    first = order - k
    hit = _oracle(k, guarded, family).value(k + 1, view)
    if not first:
        return hit
    pure = _oracle(k, False, family).value(k + 1, view)
    repetitions = (1 << first) - 1
    return Value(
        hit.solved + repetitions * pure.solved,
        hit.neg_cost + repetitions * pure.neg_cost - 2 * m.n * first,
    )


def feedback_action(obs: FeedbackObservation) -> int | None:
    """Optimal success count for the fixed feedback task, using only its public view."""
    a = ForecastInstrument(obs.order, "left", obs.guarded, obs.family)
    b = ForecastInstrument(obs.order, "right", obs.guarded, obs.family)
    if obs.view not in VIEWS or obs.remaining < 0:
        raise ValueError("invalid observation")
    if (obs.view == "known" and obs.arm not in ("left", "right")) or (
        obs.view != "known" and obs.arm is not None
    ):
        raise ValueError("wrong arm disclosure")
    history = tuple(_measurements(obs.history, a.m))
    if obs.view != "mask" and obs.informative:
        raise ValueError("unexpected informative mask")
    if obs.view != "counts" and obs.counts:
        raise ValueError("unexpected forecasts")
    if not obs.remaining:
        return None
    design = obs.family if type(obs.family) is DisclosureDesign else None
    prefix = design.prefix if design else tuple(range(5, obs.order - 1))
    if tuple(j for j, _ in history[:len(prefix)]) != prefix[:len(history)]:
        raise ValueError("history does not follow this policy's common prefix")

    # Through depth k-1 the displayed forecasts were identical under
    # both settings. Only the current forecast could have disclosed one.
    if obs.view == "counts":
        possible = tuple(_signals(device, history) == obs.counts for device in (a, b))
    elif obs.view == "mask":
        possible = tuple(_mask(device, history) == obs.informative for device in (a, b))
    else:
        possible = tuple(obs.arm is None or obs.arm == d.arm for d in (a, b))

    if not any(possible):
        raise ValueError("no setting gives this disclosure")
    if len(history) < len(prefix):
        return prefix[len(history)]
    positives = sum(y for _, y in history[:len(prefix)])
    guarded = obs.guarded and not positives
    k = obs.order - len(prefix)
    residual = design.residual(positives) if design else obs.family
    stop = a.e
    if obs.guarded and not guarded:
        stop -= 2 if obs.family == "routing" else 1
    tests = tuple(range(k-1)) + tuple(range(obs.order-1, stop)) + (a.e,)
    suffix = tuple(
        (tests.index(j), bit ^ ((positives & 1) if j == a.e else 0))
        for j, bit in history[len(prefix):]
    )
    choice = _oracle(k, guarded, residual).choose(
        obs.remaining, suffix, view=obs.view, arms=possible
    )
    return None if choice is None else tests[choice]
