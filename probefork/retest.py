"""Distinguish two arrangements by retesting one specimen under a hidden setting.

See docs/retest.md for sharp fixed and adaptive bounds. The likelihood
calculation counts address completions. The simulator decodes a single
name or executes actual gates or grating fields.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from .completions import EnumerationLimit
from .core import History, Result, _index
from .depth import DepthChallenge
from .flags import FlagChallenge


@dataclass(frozen=True)
class RetestValue:
    identified: Fraction
    variation: Fraction

    @property
    def guessing(self):
        """Accuracy under a fair prior if a guess is required, never the reward."""
        return (1+self.variation)/2


@dataclass(frozen=True)
class RetestReport:
    """Likelihood numerators in A,B order, with a shared unreduced denominator."""

    verdict: str
    counts: tuple[int, int]
    denominator: int


def _count(k, u, v, flip, odd):
    """Count addresses q of given parity with q matching u and q XOR flip matching v."""
    m, a = u
    n, b = v
    b ^= flip & n
    if (a ^ b) & m & n:
        return 0
    free = k - (m | n).bit_count()
    if free:
        return 1 << (free-1)
    return int((a | b).bit_count() % 2 == odd)


@dataclass(frozen=True)
class RetestView:
    order: int
    budget: int
    redraw: bool = True
    history: History = ()
    design: str = "depth"

    def __post_init__(self):
        if self.design not in ("depth", "flags"):
            raise ValueError("choose depth or flags")
        _ = self.challenge  # Validate the order even with an empty history.
        if type(self.budget) is not int or self.budget < 0 or type(self.redraw) is not bool:
            raise ValueError("invalid budget or redraw flag")
        if type(self.history) is not tuple or len(self.history) > self.budget:
            raise ValueError("invalid history length")
        used = set()
        for item in self.history:
            if (type(item) is not tuple or len(item) != 2 or not _index(item[0], self.e+1)
                    or not _index(item[1], 2) or (item[0] != self.e and item[0] in used)):
                raise ValueError("invalid measurement record")
            used.add(item[0])

    @property
    def challenge(self):
        return (FlagChallenge if self.design == "flags" else DepthChallenge)(self.order)

    @property
    def e(self):
        """Only test e can be repeated."""
        return self.challenge.width-1

    def permits(self, j):
        """Check a test without enumerating the potentially large set of flag indices."""
        return (_index(j, self.e+1) and len(self.history) < self.budget
                and (j == self.e or all(i != j for i, _ in self.history)))

    @property
    def available(self):
        if len(self.history) == self.budget:
            return ()
        if self.e+1 > 1 << 20:
            raise EnumerationLimit("use permits(j) for a very wide menu")
        seen = {j for j, _ in self.history}
        return tuple(j for j in range(self.e) if j not in seen) + (self.e,)

    @property
    def equivalent(self):
        """The two laws agree for every experiment within the original budget."""
        return not self.redraw or self.budget < self.order+2

    @property
    def no_proof(self):
        """The laws differ but every possible record still has a rival explanation."""
        return self.design == "flags" and self.redraw and self.budget == self.order+2

    def optima(self):
        """Initial adaptive optimum and nondominated fixed designs with witnesses.

        Randomization among logged lists interpolates the fixed points. Values
        count arrangement identifications. Equal laws earn a separate proof.
        """
        k, b = self.order, self.budget
        if self.equivalent:
            zero = RetestValue(Fraction(0), Fraction(0))
            return zero, ((zero, ()),)

        def switch(t):
            return 1 - Fraction(1, 1 << (t-1)) if t >= 2 else Fraction(0)

        if self.design == "flags":
            sites = 1 << k
            adaptive = RetestValue(switch(b-k-1)/4, switch(b-k)/2)
            batches = []
            for q in range(min(sites, b-k-2)+1):
                t = b-k-q
                value = RetestValue(q*switch(t)/(4*sites), switch(t)/2)
                if not batches or value.identified > batches[-1][0].identified:
                    tests = (*range(k), *range(k+1, k+1+q)) + (self.e,)*t
                    batches.append((value, tests))
            return adaptive, tuple(batches)

        def detect(ordinary):
            return switch(b-ordinary)/(2*k+5)

        one, both = detect(k), detect(2*k)
        optimal = RetestValue(one+detect((3*k+1)//2), 4*one)
        batches = [(RetestValue(one, 4*one), tuple(range(k)) + (self.e,)*(b-k))]
        if both:
            batches.append((RetestValue(2*both, 4*both), tuple(range(2*k)) + (self.e,)*(b-2*k)))
        return optimal, tuple(batches)

    def _groups(self, readings):
        """Parity counts of diagonal pairs, other variable names and always-zero names."""
        if self.design == "flags":
            return self.challenge.groups(readings)
        k = self.order
        marker = readings.get(self.e-1)

        def address(start):
            known = bits = 0
            for i in range(k):
                if start+i in readings:
                    known |= 1 << i
                    bits |= readings[start+i] << i
            return known, bits

        u, v = address(0), address(k)
        # Even and odd diagonal sites hold two names each. Edges have
        # complementary settings. Marker names always answer zero.
        even = odd = edges = tags = 0
        if marker != 1:
            even, odd = (_count(k, u, v, 0, parity) for parity in (0, 1))
            edges = sum(_count(k, u, v, 1 << j, 1) for j in range(k))
        if marker != 0:
            tags = _count(k, u, v, 1, 1)
        return even, odd, 2*edges, tags

    def prove(self):
        """Count compatible setting draws exactly for each arrangement."""
        even, odd, other, tags = self._groups(dict(self.history))
        sequence = [bit for j, bit in self.history if j == self.e]
        draws = 1 << (len(sequence) if self.redraw else int(bool(sequence)))
        total = self.challenge.names * draws
        if not sequence:
            counts = (2*(even+odd)+other+tags,)*2
        else:
            changed = len(set(sequence)) == 2
            if changed and not self.redraw:
                raise ValueError("a frozen reading cannot change")

            def mass(pure, mixed):
                # Exactly one pure name emits a given constant sequence.
                # Each mixed name admits exactly one setting sequence.
                fixed = 0 if changed else pure + tags*(sequence[0] == 0)
                return fixed*draws + 2*mixed + other

            counts = (mass(even, odd), mass(odd, even))
        a, b = counts
        if not (a or b):
            raise ValueError("record impossible on either arrangement")
        verdict = ("equivalent" if self.equivalent else
                   "no-proof" if self.no_proof else
                   "A" if not b else "B" if not a else "unresolved")
        return RetestReport(verdict, counts, total)

    def verify(self, report):
        try:
            expected = self.prove()
        except ValueError:
            return False
        return (type(report) is RetestReport and type(report.verdict) is str
                and type(report.counts) is tuple and len(report.counts) == 2
                and all(type(x) is int for x in report.counts)
                and type(report.denominator) is int and report == expected)

    def choose(self):
        """A single policy attaining both optima from the empty history."""
        k = self.order
        if self.equivalent or len(self.history) == self.budget:
            return None
        repeat = [value for i, value in self.history if i == self.e]
        different = len(set(repeat)) == 2
        if not different and len(repeat) < self.budget-k:
            return self.e

        if self.design == "flags":
            done = dict(self.history)
            for j in range(k):
                if j not in done:
                    return j
            address = sum(done[i] << i for i in range(k))
            flag = k+1+address
            return flag if different and flag not in done else None

        # Read each coordinate somewhere before choosing which side to finish.
        left = self.budget-len(repeat)
        split = k//2 if 2*left >= 3*k else k
        sites = tuple(i if i < split else k+i for i in range(k))
        done = dict(self.history)
        for j in sites:
            if j not in done:
                return j
        if different:
            parity = sum(done[j] for j in sites) % 2
            if (parity == 0 or split < k) and not any(
                i in done and i+k in done and done[i] != done[i+k] for i in range(k)
            ):
                return next((i for i in range(k*parity, k*parity+k) if i not in done), None)
        return None


def _decode(k, row):
    """Random access to the name order in DepthChallenge._rows, including exceptions."""
    size = 1 << k
    if row < 2*size:
        a, i = divmod(row, 2)
        y = i ^ (a.bit_count() & 1)
        return a, a, 0, i, y, 1-y

    def odd(index):
        return (index << 1) | (1 ^ (index.bit_count() & 1))

    row -= 2*size
    if row < k*size:
        pair, i = divmod(row, 2)
        index, j = divmod(pair, k)
        q = odd(index)
        p = q ^ (1 << j)
        x = int((q == 1) ^ (p == 0)) if q in (1, 2) and p in (0, 3) else i
        return q, p, 0, x, 1-x, 1-x
    q = odd(row-k*size)
    return q, q ^ 1, 1, 0, 0, 0


class RetestEpisode:
    """The referee holds the name, arrangement and private setting stream.

    Supply one fair bit per possible purchase. In frozen mode only the first
    bit can affect readings. A fresh bit is used only on purchases of e.
    """

    def __init__(self, order, budget, arrangement, row, settings, *, redraw=True, device=None,
                 design="depth"):
        view = RetestView(order, budget, redraw, design=design)
        challenge = view.challenge
        if (type(arrangement) is not str or arrangement not in ("A", "B")
                or not _index(row, challenge.names) or type(settings) is not tuple
                or len(settings) != budget or not all(_index(bit, 2) for bit in settings)):
            raise ValueError("invalid arrangement, name or setting stream")
        self._initial = view
        self._draws = settings
        self._history = ()
        self._done = False
        side = int(arrangement == "B")
        if device is None and design == "flags":
            self._read = lambda j, s: challenge.read(row, j, (1+side)*s)
        elif device is None:
            q, p, marker, x, y, z = _decode(order, row)
            ordinary = q | (p << order) | (marker << (2*order))
            self._read = lambda j, s: ((x, (y, z)[side])[s] if j == view.e
                                       else (ordinary >> j) & 1)
        else:
            pair = challenge.families(device)[side]
            panels = pair.left, pair.right
            self._read = lambda j, s: panels[s].read(row, j)

    def observe(self):
        return replace(self._initial, history=self._history)

    def measure(self, test):
        if self._done:
            raise RuntimeError("already submitted")
        view = self.observe()
        if not view.permits(test):
            raise ValueError("unavailable measurement")
        used = sum(j == view.e for j, _ in self._history) if view.redraw else 0
        bit = self._read(test, self._draws[used])
        self._history += ((test, bit),)
        return self.observe()

    def submit(self, report):
        if self._done:
            raise RuntimeError("already submitted")
        self._done = True
        valid = self.observe().verify(report)
        claim = (type(report) is RetestReport and type(report.verdict) is str
                 and report.verdict in ("A", "B", "equivalent", "no-proof"))
        return Result(valid, int(claim) if valid else -1, len(self._history), not valid and claim)
