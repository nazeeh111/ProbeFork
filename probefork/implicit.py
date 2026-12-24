"""The higher-order pairs as executable instruments without dense response tables.

A candidate's public name is its complete word on A, not a dense array
index. The most significant bit is A's version of the optional test. All
other bits are ordinary readings. The branch counter and rank selection
store just the exceptional sites of a regular binary response model.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache, lru_cache
from itertools import combinations, count
from math import comb
from random import Random
from types import MappingProxyType
from typing import Literal

from .core import History, Panel, Result, Table, Verdict, _index, _measurements, indices

Arm = Literal["left", "right", "base"]
_FLIP = frozenset((3, 6, 11, 14, 20, 26, 29, 37, 41, 46, 51, 59, 62))
_FIXED = frozenset((2, 4, 25, 40, 42, 44, 50, 58, 60))
_LONE = (0, 56)


def _check_order(order):
    if type(order) is not int or order < 3:
        raise ValueError("the higher-order family starts at order three")


def _lengths(d):
    if d < 15:
        return d // 2, d - d // 2
    p = 3
    while (1 << (p - 1)) < comb(d - p, 3):
        p += 1
    return p, d - p


def start_counts(order: int) -> dict[str, int]:
    """Proved optimal certification counts at the first unmatched budget.

    This arithmetic does not build an instrument or enumerate a policy.
    The two minimum-width instruments have no optimal opening in common.
    """
    _check_order(order)
    d = order - 3
    p, s = _lengths(d)
    groups = 0 if d < 2 else ((p + 2) // 3 + (s + 2) // 3 if d < 15 else comb(p, 3) + comb(s, 3))
    n = 54 + 120 * ((1 << d) - 1) - 14 * groups - 8 * int(d == 1)
    a = 6 + 2 * groups + 2 * int(d == 1)
    return dict(
        order=order,
        tests=order + 4,
        budget=order + 1,
        rows=n,
        faces=groups,
        fixed=2,
        left=a,
        right=a - 1,
    )


def _groups(payload):
    for i in range(0, len(payload), 3):
        group = payload[i : i + 3]
        if len(group) < 3:
            group = payload[-3:]
        yield tuple(group) + (5, 1)[: 3 - len(group)]


def _faces(d, blocks):
    if d < 2:
        return
    for side in (0, 1):
        marker, payload = blocks[side], blocks[1 - side]
        if d < 15:
            tags = (1 << i for i in range(len(marker)))
            triples = _groups(payload)
        else:
            tags = (i for i in count(1) if i.bit_count() & 1)
            triples = combinations(payload, 3)
        for triple in triples:
            label = next(tags)
            if label.bit_length() > len(marker):
                raise ValueError("marker capacity exceeded")
            anchor = (1 if side == 0 else 25) | (label << marker[0])
            yield side, label, anchor, triple


def _pack_columns(words, width):
    """Transpose low bits of words into integer columns in linear output space."""
    cols = [bytearray((len(words) + 7) // 8) for _ in range(width)]
    for i, word in enumerate(words):
        byte, shift = divmod(i, 8)
        value = 1 << shift
        for j in indices(word):
            cols[j][byte] |= value
    return tuple(int.from_bytes(c, "little") for c in cols)


@dataclass(frozen=True)
class _Design:
    blocks: tuple[tuple[int, ...], tuple[int, ...]]
    routes: tuple
    holes: frozenset[int]
    exceptions: tuple[int, ...]
    all_exceptions: int


@lru_cache(maxsize=8)
def _design(order):
    d = order - 3
    p, s = _lengths(d)
    blocks = (tuple(range(6, 6 + p)), tuple(range(6 + p, 6 + d)))
    routes = ({}, {})
    holes = {64 + w for w in (24, 26, 28, 30)} if d == 1 else set()
    for side, label, anchor, triple in _faces(d, blocks):
        routes[side][label] = triple
        for mask in range(1, 8):
            holes.add(anchor ^ sum(1 << triple[i] for i in range(3) if mask >> i & 1))
    # An ordinary site with low flags other than 111 normally has two
    # rows. Remove missing sites and both one-row exceptions temporarily.
    seed = {v for v in range(64) if v & 7 != 7 and v not in _FLIP | _FIXED}
    if len(holes) != 7 * start_counts(order)["faces"] + 4 * int(d == 1):
        raise ValueError("intersecting deletions")
    exc = tuple(sorted(seed | holes))
    return _Design(
        blocks,
        tuple(map(MappingProxyType, routes)),
        frozenset(holes),
        _pack_columns(exc, order + 3),
        (1 << len(exc)) - 1,
    )


def _exchange(site):
    if site & 7 == 7:
        return True
    return site in _FLIP if site < 64 else (site & 63) not in _LONE


@dataclass(frozen=True)
class Implicit:
    """A public symbolic menu with the same row names on every arm.

    Use left or right for an upgraded menu and base to remove the last
    test. The known prior is uniform over the same finite candidate set.
    The measurement index is zero-based. Budgets count genuine readings.
    """

    order: int = 18
    arm: Arm = "left"

    def __post_init__(self):
        _check_order(self.order)
        if self.arm not in ("left", "right", "base"):
            raise ValueError("choose left, right or base")

    @property
    def n(self):
        return start_counts(self.order)["rows"]

    @property
    def e(self):
        return self.order + 3

    @property
    def m(self):
        return self.e + int(self.arm != "base")

    @property
    def _layout(self):
        return _design(self.order)

    def contains(self, name: int) -> bool:
        if not _index(name, 1 << (self.e + 1)):
            return False
        site = name & ((1 << self.e) - 1)
        if site & 7 == 7:
            return name >> self.e == ((site >> 3).bit_count() & 1)
        if site in _LONE:
            return name >> self.e == 1
        if site < 64:
            return site in _FLIP or site in _FIXED
        return site not in self._layout.holes

    def _changes_at(self, ordinary):
        return _exchange(ordinary)

    def word(self, name: int) -> int:
        if not self.contains(name):
            raise ValueError("unknown mechanism name")
        site = name & ((1 << self.e) - 1)
        if self.arm == "base":
            return site
        if self.arm == "right" and self._changes_at(site):
            return name ^ (1 << self.e)
        return name

    def read(self, name: int, j: int) -> int:
        if not _index(j, self.m):
            raise ValueError("unknown test")
        return self.word(name) >> j & 1

    def specimen(self, name: int) -> Panel:
        """One executable optical specimen for verification or physical simulation.

        All arms share its geometry. This export contains the hidden mechanism
        and is for a referee to use. It is not an agent observation.
        """
        from .realize import grating

        if not self.contains(name):
            raise ValueError("unknown mechanism name")
        ordinary = tuple(name >> j & 1 for j in range(self.e))
        a = name >> self.e
        b = a ^ int(self._changes_at(name & ((1 << self.e) - 1)))
        # Third slot in the grating code is an unused reference channel.
        device, probes = grating(Table(1, (*ordinary, a, b, 0)))
        active = probes[: self.e]
        if self.arm != "base":
            active.append(probes[self.e + int(self.arm == "right")])
        return Panel.from_dict(dict(**device, probes=active, invert=[0] * self.m))

    def _pattern(self, history):
        mask = bits = 0
        for j, x in _measurements(history, self.m):
            mask |= 1 << j
            bits |= x << j
        return mask, bits

    def _count(self, mask, bits):
        """Cardinality of a cylinder, including zero for inconsistent evidence."""
        key = (1 << self.e) - 1
        marked = bool(mask >> self.e)
        bit = bits >> self.e
        mask &= key
        bits &= key
        layout = self._layout
        excluded = layout.all_exceptions
        for j in indices(mask):
            col = layout.exceptions[j]
            excluded &= col if bits >> j & 1 else ~col
        # The 111 slice has exactly one row over each assignment to
        # all higher ordinary bits, with the optional bit given by parity.
        free = self.order - (mask >> 3).bit_count()
        count_high = 1 << free
        parity = (mask & 7) == (bits & 7)
        flags = 1 << (3 - (mask & 7).bit_count())
        pairs = (flags - int(parity)) * count_high - excluded.bit_count()
        answer = pairs * (1 if marked else 2)
        if not marked or bit:
            answer += sum(w & mask == bits for w in _LONE)
        if parity:
            if not marked:
                answer += count_high
            elif free:
                answer += count_high // 2
            else:
                y = ((bits >> 3).bit_count() & 1) ^ int(self.arm == "right")
                answer += int(bit == y)
        return answer

    def count(self, history: History = ()) -> int:
        """Number of candidate names consistent with all specified readings."""
        return self._count(*self._pattern(history))

    def branches(self, history: History = ()) -> dict[int, tuple[int, int]]:
        """Project both possible answers to every unused test without a purchase."""
        mask, bits = self._pattern(history)
        total = self._count(mask, bits)
        if not total:
            raise ValueError("inconsistent transcript")
        out = {}
        for j in indices(((1 << self.m) - 1) ^ mask):
            low = self._count(mask | 1 << j, bits)
            out[j] = (low, total - low)
        return out

    def unrank(self, index: int, history: History = ()) -> int:
        """Return the zero-based survivor of this rank in canonical site order.

        Sort by ordinary site, then by the reading on arm A. All arms use the
        same names and order, even when their optional readings disagree.
        """
        mask, bits = self._pattern(history)
        if not _index(index, self._count(mask, bits)):
            raise ValueError("rank outside surviving set")
        for j in reversed(range(self.e)):
            if mask >> j & 1:
                continue
            mask |= 1 << j
            low = self._count(mask, bits)
            if index >= low:
                index -= low
                bits |= 1 << j
        site = bits & ((1 << self.e) - 1)
        for name in (site, site | (1 << self.e)):
            if self.contains(name) and self.word(name) & mask == bits:
                if not index:
                    return name
                index -= 1
        raise RuntimeError("inconsistent response model")

    def sample(self, seed: int, history: History = ()) -> int:
        """Draw exactly uniformly from the current finite support."""
        transcript = tuple(_measurements(history, self.m))
        size = self.count(transcript)
        if not size:
            raise ValueError("inconsistent transcript")
        return self.unrank(Random(seed).randrange(size), transcript)

    def prove(self, history: History = ()) -> "ImplicitReport":
        """Give an exact set descriptor, count and concrete supporting names."""
        valid = tuple(_measurements(history, self.m))
        mask, bits = self._pattern(valid)
        size = self._count(mask, bits)
        if not size:
            raise ValueError("inconsistent transcript")
        if size == 1:
            return ImplicitReport("identified", mask, bits, size, (self.unrank(0, valid),))
        for j, (a, b) in self.branches(valid).items():
            if a and b:
                names = tuple(self.unrank(0, valid + ((j, y),)) for y in (0, 1))
                return ImplicitReport("unresolved", mask, bits, size, names, j)
        names = tuple(self.unrank(i, valid) for i in range(size))
        return ImplicitReport("ambiguous", mask, bits, size, names)

    def verify(self, history: History, report: "ImplicitReport", *, budget: int) -> bool:
        """Reconstruct the survivor cylinder from a trusted, affordable transcript."""
        if type(report) is not ImplicitReport or type(budget) is not int or budget < 0:
            return False
        if (
            type(report.verdict) is not str
            or type(report.witnesses) is not tuple
            or not 1 <= len(report.witnesses) <= 2
            or any(type(i) is not int for i in (report.mask, report.bits, report.size))
        ):
            return False
        try:
            mask, bits = self._pattern(history)
        except (ValueError, TypeError):
            return False
        if mask.bit_count() > budget or (mask, bits) != (report.mask, report.bits):
            return False
        if report.size < 1 or report.size != self._count(mask, bits):
            return False
        names = report.witnesses
        if any(not self.contains(i) for i in names) or len(set(names)) != len(names):
            return False
        words = [self.word(i) for i in names]
        if any(w & mask != bits for w in words):
            return False
        if report.verdict == "unresolved":
            j = report.separator
            return _index(j, self.m) and len(words) == 2 and (words[0] ^ words[1]) >> j & 1 == 1
        if report.separator is not None or report.size != len(words):
            return False
        if report.verdict == "identified":
            return len(words) == 1
        return report.verdict == "ambiguous" and len(words) > 1 and len(set(words)) == 1


@dataclass(frozen=True)
class ImplicitReport:
    """Exact set {name : word(name) AND mask == bits}, plus checkable witnesses.

    A positive claim gives every remaining name. An unresolved report supplies
    two surviving names that disagree on its nominated test.
    """

    verdict: Verdict
    mask: int
    bits: int
    size: int
    witnesses: tuple[int, ...]
    separator: int | None = None


@dataclass(frozen=True)
class ImplicitObservation:
    instrument: Implicit
    history: History
    remaining: int

    @property
    def available(self):
        if self.remaining <= 0:
            return ()
        used = {j for j, _ in self.history}
        return tuple(j for j in range(self.instrument.m) if j not in used)


class ImplicitEpisode:
    """A trusted referee for an exponentially large menu of possible devices."""

    def __init__(
        self, instrument: Implicit, name: int, budget: int | None = None, *, grating: bool = False
    ):
        from .feedback import ForecastInstrument
        from .mixture import Mixture

        if type(instrument) not in (Implicit, Mixture, ForecastInstrument) or not instrument.contains(name):
            raise ValueError("invalid instrument or mechanism")
        if budget is None:
            budget = instrument.order + 1
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid budget")
        self._instrument = replace(instrument)
        if type(grating) is not bool:
            raise ValueError("grating flag must be boolean")
        self._specimen = instrument.specimen(name).as_dict() if grating else None
        self._name = name
        self._budget = budget
        self._history: History = ()
        self._done = False

    def observe(self) -> ImplicitObservation:
        public = replace(self._instrument)
        return ImplicitObservation(public, self._history, self._budget - len(self._history))

    def measure(self, j: int) -> ImplicitObservation:
        if self._done:
            raise RuntimeError("episode already submitted")
        if not _index(j, self._instrument.m) or j not in self.observe().available:
            raise ValueError("unavailable measurement")
        if self._specimen is None:
            bit = self._instrument.read(self._name, j)
        else:
            from .domains.optics import measure

            p = self._specimen
            bit = measure(p["apparatus"], p["hypotheses"][0], p["probes"][j])
        self._history += ((j, bit),)
        return self.observe()

    def submit(self, report: ImplicitReport) -> Result:
        if self._done:
            raise RuntimeError("episode already submitted")
        self._done = True
        ok = self._instrument.verify(self._history, report, budget=self._budget)
        positive = (
            type(report) is ImplicitReport
            and type(report.verdict) is str
            and report.verdict in ("identified", "ambiguous")
        )
        return Result(ok, int(positive) if ok else -1, len(self._history), positive and not ok)


def explicit_starts(order: int = 3) -> Table:
    """Expand small orders for the circuit and diffraction compilers.

    Columns are the common tests, A, B and a control. The control has the
    same marginal as A and preserves the old resolution. Use Implicit
    instead of a dense table at larger orders.
    """
    _check_order(order)
    if order > 8:
        raise ValueError(
            "dense export supports orders 3 through 8. Use Implicit for larger systems"
        )
    a, b = Implicit(order, "left"), Implicit(order, "right")
    key = 1 << a.e
    names = []
    twins = []
    lone = []
    for site in range(key):
        group = [name for name in (site, site | key) if a.contains(name)]
        if group:
            (lone if len(group) == 1 else twins).append(((1 << len(group)) - 1) << len(names))
            names.extend(group)
    if len(names) != a.n:
        raise ValueError("different number of hypotheses")
    old_and_a = _pack_columns(names, a.m)
    other = sum(((b.word(name) >> b.e) & 1) << i for i, name in enumerate(names))
    required = old_and_a[-1].bit_count()
    full = (1 << a.n) - 1
    forbidden = {x for c in old_and_a[:-1] for x in (c, c ^ full)}
    # Avoid a scan over subsets of blocks. The needed number of doubletons
    # fits in a strict prefix, and each cyclic window gives a distinct cut.
    windows = twins + twins
    for i in range(len(twins)):
        control = sum(windows[i : i + required // 2]) + (lone[0] if required & 1 else 0)
        if control.bit_count() == required and control not in forbidden:
            return Table(a.n, (*old_and_a, other, control))
    raise ValueError("no valid control")


@cache
def _small_plan(order, opening):
    """One common tree, optimized by summing the two instruments' leaf counts."""
    if order not in (3, 4) or opening not in ("left", "right"):
        raise ValueError("unexpected seed")
    t = explicit_starts(order)
    cols = [(*t.columns[:-3], c) for c in t.columns[-3:-1]]

    @cache
    def best(left, right, h, forced=None):
        if h == 0 or left.bit_count() <= 1:
            return (int(left.bit_count() == 1) + int(right.bit_count() == 1), None)
        if left.bit_count() != right.bit_count():
            raise ValueError("prefix size mismatch")
        winner = (-1, None)
        for j, (a, b) in enumerate(zip(*cols, strict=True)):
            if (forced is not None and j != forced) or left & a in (0, left):
                continue
            route = order == 3 and h == 4 and j == 6
            x, low = best(left & ~a, right & ~b, h - 1, 4 if route else None)
            y, high = best(left & a, right & b, h - 1, 3 if route else None)
            if x + y > winner[0]:
                winner = x + y, (j, low, high)
        return winner

    value, tree = best(t.full, t.full, order + 1, order + 3 if opening == "left" else 3)
    best.cache_clear()
    if value != (10 if order == 3 else 14):
        raise ValueError("seed tree did not attain the common bound")
    return tree


def _policy(instrument):
    """Generate one attaining tree from the proof. Receive public bits via send()."""
    order = instrument.order
    opening = instrument.arm
    carried = {}
    seed = _small_plan(order if order <= 4 else 3, opening)
    if order >= 5:
        if opening == "left":
            action, lo, hi = seed
            if action != 6:
                raise ValueError("unexpected first seed test")
            bit = yield instrument.e
            carried[instrument.e] = bit
            seed = hi if bit else lo
        j, lo, hi = seed
        if j not in (3, 4):
            raise ValueError("incorrect routing test")
        beta = yield j
        seed = hi if beta else lo
        carried[j] = beta
        layout = instrument._layout
        marker = layout.blocks[beta]
        label = 0
        for i, action in enumerate(marker):
            bit = yield action
            label |= bit << i
            carried[action] = bit
            if label:
                # Odd tags are assigned in order. With unit-vector tags a
                # nonzero prefix can only be extended by zeros.
                smallest = label if label.bit_count() & 1 else label | (1 << (i + 1))
                if smallest not in layout.routes[beta]:
                    return
        triple = layout.routes[beta].get(label)
        if triple is not None:
            anchor = (1 if beta == 0 else 25) | (label << marker[0])
            for action in range(instrument.m):
                if action not in triple and action not in carried:
                    answer = yield action
                    if action != instrument.e and answer != (anchor >> action & 1):
                        return
            return
        if label:
            return
        for action in layout.blocks[1 - beta]:
            if (yield action):
                return
        order = 3
    while seed is not None:
        j, lo, hi = seed
        answer = yield (instrument.e if j == order + 3 else j)
        seed = hi if answer else lo


def shared_start(
    order: int, history: History = (), *, opening: Literal["left", "right"] = "right"
) -> int | None:
    """Next test of a prescribed common tree, or None to request the exact reader.

    The caller selects a tree once at reset. No arm label, forecasts or
    hidden name are used here. On either arm the right tree certifies V_B
    cases. The left tree certifies V_A on A and V_B-1 on B. A fair coin
    between them incurs the minimum worst-arm regret of 1/(2N).
    """
    if opening not in ("left", "right"):
        raise ValueError("choose the left or right tree")
    template = Implicit(order, opening)
    transcript = tuple(_measurements(history, template.m))
    if len(transcript) > order + 1:
        raise ValueError("history exceeds the tree budget")
    if not template.count(transcript) and not Implicit(
        order, "right" if opening == "left" else "left"
    ).count(transcript):
        raise ValueError("inconsistent transcript")
    policy = _policy(template)
    step = next(policy, None)
    for j, bit in transcript:
        if j != step:
            raise ValueError("history does not follow the prescribed tree")
        try:
            step = policy.send(bit)
        except StopIteration:
            step = None
    return step


def optimal_start_policy(observation: ImplicitObservation) -> int | ImplicitReport:
    """Follow a count-optimal tree from the full population at budget order+1.

    A certificate is returned at every leaf. The policy is only defined
    along its own transcripts on the two upgraded instruments. It rejects
    an off-policy prefix instead of claiming a conditional optimum there.
    """
    device = observation.instrument
    if type(device) is not Implicit:
        raise ValueError("the opening construction requires an Implicit instrument")
    if device.arm == "base":
        raise ValueError("the theorem concerns the two upgrades")
    transcript = tuple(_measurements(observation.history, device.m))
    if (
        type(observation.remaining) is not int
        or observation.remaining < 0
        or (len(transcript) + observation.remaining != device.order + 1)
    ):
        raise ValueError("start with the order-plus-one budget")
    live = device.count(transcript)
    if not live:
        raise ValueError("inconsistent transcript")
    step = shared_start(device.order, transcript, opening=device.arm)
    if step is None or not observation.remaining or live == 1:
        return device.prove(transcript)
    return step
