"""Choose how much help the controller gets from a mask and from actual counts.

The design is explicit on small tables and has exact integer values at
arbitrary order. See the paper's proof for the two boundary corrections.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb

from .core import Panel, Table
from .implicit import _pack_columns


def _counts(t, b, d, guarded, cumulative, layer):
    # The three amounts are numbers of contexts, not probabilities of a name.
    light = cumulative[b+1]
    middle = cumulative[d+1] - light
    heavy = (1 << t) - light - middle
    n = 8*light + 4*middle + 2*heavy + 8*guarded
    raw = 2*light + 4*middle + 4*heavy + 16*guarded
    mask = 2*light + 8*middle + 4*heavy + 16*guarded
    counts = 4*light + 8*middle + 4*heavy + 2*guarded
    u = layer[b+1]
    if b == d:
        return n, raw + 8*u, mask + 8*u, counts + 6*u
    return n, raw + 6*u + 4*layer[d+1], mask + 2*u, counts


@lru_cache(maxsize=32)
def _binomial(t):
    # Pad at -1 and t, then get cumulative counts by Pascal's identity.
    layer = [0, *(comb(t-1, i) for i in range(t)), 0]
    cumulative = [0]
    for a, b in zip(layer, layer[1:]):
        cumulative.append(cumulative[-1]+a+b)
    return cumulative, layer


def _check(order, guarded):
    if type(guarded) is not bool or type(order) is not int or order < (6 if guarded else 3):
        raise ValueError("use order >= 6 for guarded designs, >= 3 for unguarded")


@dataclass(frozen=True)
class DisclosureDesign:
    """Binary instruments with matched labeled counts through order k.

    A name has k-1 context bits. Its context weight determines which
    ordinary sites are present. Both settings agree on every named
    fixed diagnosis. With guards, a permutation and polarity flips of
    the sensors cannot turn one response multiset into the other.
    """

    order: int = 9
    balance: int = 5
    routing: int = 7
    guarded: bool = True

    def __post_init__(self):
        _check(self.order, self.guarded)
        if (type(self.balance) is not int or type(self.routing) is not int
                or not (5 if self.guarded else -1) <= self.balance <= self.routing < self.order):
            raise ValueError("invalid context weight thresholds")

    @property
    def prefix(self):
        """Tests paid before exact local search. Unused positions stay available."""
        return tuple(range(5 if self.guarded else 2, self.order-1))

    def residual(self, positives):
        """Smaller design after the prescribed context measurements."""
        if type(positives) is not int or not 0 <= positives <= len(self.prefix):
            raise ValueError("inconsistent prefix weight")
        k = self.order - len(self.prefix)
        b, d = (min(k-1, max(-1, z-positives)) for z in (self.balance, self.routing))
        return DisclosureDesign(k, b, d, self.guarded and positives == 0)

    def instrument(self, arm="left"):
        """Implicit physical device. Its name is the complete word on the left."""
        from .feedback import ForecastInstrument

        return ForecastInstrument(self.order, arm, self.guarded, self)

    def _core_count(self, arm, mask, bits):
        # The two sites present at every context have complementary parity.
        # Additional sites always come with both e values. Count them by
        # the number of context completions below the corresponding threshold.
        t = self.order - 1
        e = self.width - 1
        context = (1 << t) - 1
        q = (bits & context).bit_count()
        free = t - (mask & context).bit_count()
        asks_e = mask >> e
        used = mask & ~context & ((1 << e)-1)
        total = 0
        for route, code in enumerate((6, 5)):
            if (code << t ^ bits) & used:
                continue
            if not asks_e:
                total += 1 << free
            elif free:
                total += 1 << (free-1)
            else:
                actual = route ^ (q & 1) ^ int(arm == "right")
                total += int(actual == bits >> e)
        for code, threshold in ((1, self.balance), (2, self.balance), (4, self.routing)):
            if (code << t ^ bits) & used or threshold < q:
                continue
            if threshold >= free + q:
                number = 1 << free
            else:
                number = _binomial(free)[0][threshold-q+1]
            total += (2-asks_e) * number
        return total

    @property
    def width(self):
        return self.order + 3 + self.guarded

    @property
    def budget(self):
        return self.order + 1

    def _totals(self):
        t = self.order - 1
        return _counts(t, self.balance, self.routing, self.guarded, *_binomial(t))

    @property
    def n(self):
        """Number of names per instrument."""
        return self._totals()[0]

    @property
    def successes(self):
        """Maximum successes pooled over both settings with the reader informed."""
        from .feedback import VIEWS

        _, r, m, c = self._totals()
        return dict(zip(VIEWS, (r, m, c, c), strict=True))

    @property
    def gains(self):
        """Mask over raw, then exact counts over mask, in probability units."""
        n, r, m, c = self._totals()
        return Fraction(m-r, 2*n), Fraction(c-m, 2*n)

    @classmethod
    def nearest(cls, order: int, mask_gain, counts_gain, *, guarded=True):
        """Minimize squared error over this finite threshold family, in O(order²) pairs.

        Accept integers, decimal strings or Fractions. The result is the closest
        member at this order, and its actual gains may differ from the request.
        Among ties use the lexicographically first thresholds.
        """
        _check(order, guarded)
        if any(type(x) not in (int, Fraction, str) for x in (mask_gain, counts_gain)):
            raise ValueError("supply exact gains, for example '0.10' and '1/20'")
        x, y = Fraction(mask_gain), Fraction(counts_gain)
        if min(x, y) < 0 or 2*x + 8*y > 1:
            raise ValueError("gains must be nonnegative and satisfy x + 4y <= 1/2")
        t = order - 1
        bins = _binomial(t)
        best = None
        for b, d in combinations_with_replacement(range(5 if guarded else -1, order), 2):
            n, r, m, c = _counts(t, b, d, guarded, *bins)
            error = (Fraction(m-r, 2*n)-x)**2 + (Fraction(c-m, 2*n)-y)**2
            key = error, b, d
            if best is None or key < best:
                best = key
        return cls(order, best[1], best[2], guarded)

    def tables(self, *, limit=4096) -> tuple[Table, Table]:
        """Materialize the two tables in the same name order for BlindEpisode."""
        if type(limit) is not int or limit < 1 or self.order > limit.bit_length() or self.n > limit:
            raise ValueError("too many names to expand at this limit")
        step = 1 << (self.order - 1)
        high = 1 << (self.width - 1)
        words = []
        for context in range(step):
            weight = context.bit_count()
            for route in (0, 1):
                e = (weight & 1) ^ route
                codes = [5 if route else 6]
                if weight <= self.routing:
                    codes.append(4)
                if weight <= self.balance:
                    codes.extend((1, 2))
                words.extend(context + step*v + e*high for v in codes)
        changed = (1 << len(words)) - 1
        if self.guarded:
            meter = self.instrument()
            words.extend(w for w, _ in meter._extra())
        left = Table(len(words), _pack_columns(words, self.width))
        right = Table(left.n, (*left.columns[:-1], left.columns[-1] ^ changed))
        return left, right

    def panels(self, device="grating", *, limit=512) -> tuple[Panel, Panel]:
        """Embed the same pair as two fault panels or two ideal optical gratings.

        Only the last measurement changes. The compiled physical response
        tables must reproduce the ideal design exactly.
        """
        from .realize import circuit, grating

        if device not in ("grating", "circuit"):
            raise ValueError("choose circuit or grating")
        a, b = self.tables(limit=limit)
        # The third reference of the grating compiler is unused here.
        code = Table(a.n, (*a.columns, b.columns[-1], 0))
        spec, probes = (grating if device == "grating" else circuit)(code)
        pair = tuple(Panel.from_dict(dict(**spec, probes=probes[:-3]+[probe],
                                          invert=[0]*self.width)) for probe in probes[-3:-1])
        if tuple(p.compile() for p in pair) != (a, b):
            raise RuntimeError("physical response mismatch")
        return pair
