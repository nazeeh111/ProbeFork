"""Two arrangements with identical observation laws but different optimal openings.

Each arrangement has two unobserved settings. Changing one fixture swaps
an answer within each of two otherwise indistinguishable pairs of rows.
Give a controller only its arrangement's predictions and its own transcript.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import combinations, islice
from random import Random

from .core import DOMAINS, Panel, Table, partition
from .generate import Family, _attributes, _library, _panel, stratified
from .unknown import UnknownEpisode


def _require(test, message):
    if not test:
        raise ValueError(message)


def openings(a: Table, b: Table) -> tuple[int, ...]:
    """Optimal three-purchase specimen counts after each forced first test."""
    n = a.n
    _require(n == b.n and a.m == b.m, "unmatched dimensions")
    columns = tuple(x | (y << n) for x, y in zip(a.columns, b.columns, strict=True))
    full = (1 << (2*n))-1

    @cache
    def solve(live, remaining):
        if not live:
            return 0
        if ((live & a.full) | (live >> n)).bit_count() == 1:
            return live.bit_count()
        if not remaining:
            return 0
        return max((solve(child, remaining-1) + solve(live ^ child, remaining-1)
                    for c in columns if 0 < (child := live & c) < live), default=0)

    result = tuple(solve(c, 2) + solve(full ^ c, 2) for c in columns)
    solve.cache_clear()
    return result


def regret(first, second):
    """Number of identities lost when both arrangements must share the opening."""
    return max(first)+max(second)-max(x+y for x, y in zip(first, second, strict=True))


@dataclass(frozen=True)
class Placement:
    """Two matched families differing in one version of one test."""

    initial: Family
    alternate: Panel

    def arrangements(self):
        f = self.initial
        return (f.left, f.right), (f.left, self.alternate)

    def episode(self, arrangement, setting, row):
        _require(type(arrangement) is int and arrangement in (0, 1), "invalid arrangement")
        return UnknownEpisode(self.arrangements()[arrangement], setting, row, 3,
                              target="specimen")

    def as_dict(self):
        obj = self.initial.as_dict()
        other = self.alternate.as_dict()
        slot = self.initial.slot
        obj["alternative"] = [other["probes"][slot], other["invert"][slot]]
        return obj

    @classmethod
    def from_dict(cls, obj):
        _require(set(obj) == {"base", "arms", "slot", "alternative"}, "placement fields")
        replacement = dict(obj, arms=dict(obj["arms"], right=obj["alternative"]))
        return cls(Family.from_dict(obj), Family.from_dict(replacement).right)

    def tables(self):
        f = self.initial
        return {label: panel.compile() for label, panel in
                (("base", f.base), ("x", f.left), ("y", f.right),
                 ("z", self.alternate), ("control", f.control))}

    def check(self):
        """Verify physical matching, both swaps and the opening conflict."""
        f = self.initial
        f.check()
        Family(f.base, f.left, self.alternate, f.control, f.slot).check()
        tables = self.tables()
        old = tables["base"]
        _require((old.n, old.m) == (16, 6), "placement dimensions")
        x, y, z = (tables[k].columns[f.slot] for k in "xyz")
        changed = y ^ z
        p = changed & (x ^ y)
        q = changed ^ p
        _require(all(4 <= (x ^ c).bit_count() <= 12 for c in (y, z)), "distance")
        _require(all(s in old.blocks and s.bit_count() == 2 and (x & s).bit_count() == 1
                     for s in (p, q)), "expected two entire two-row cells")
        _require(sorted(tables["y"].rows()) == sorted(tables["z"].rows()), "law changed")
        forced = tuple(openings(tables["x"], tables[k]) for k in "yz")
        _require(regret(*forced) > 0, "shared optimal first test")
        return forced


def _candidates(base, extra, rng):
    groups = defaultdict(list)
    for c in extra:
        if c.bit_count() >= 3:
            groups[c.bit_count()].append(c)
    pairs = [(y, z) for group in groups.values() for y, z in combinations(group, 2)
             if (y ^ z).bit_count() == 4]
    rng.shuffle(pairs)
    for y, z in pairs:
        diff = y ^ z
        group = groups[y.bit_count()]
        for x in group:
            if (x & y & diff).bit_count() != 1 or (x & z & diff).bit_count() != 1:
                continue
            if not 4 <= (x ^ y).bit_count() <= 12:
                continue
            p = diff & (x ^ y)
            q = diff ^ p
            pool = [c for c in base if (c & p) in (0, p) and (c & q) in (0, q)
                    and (c & x).bit_count() == (c & y).bit_count()]
            if len(pool) < 6 or all((c & diff) in (0, diff) for c in pool):
                continue
            control = [c for c in group if (c & p) in (0, p) and (c & q) in (0, q)]
            if not control:
                continue
            for _ in range(3):
                cols = tuple(rng.sample(pool, 6))
                blocks = partition(16, cols)
                if p not in blocks or q not in blocks:
                    continue
                if all((s & x).bit_count() == (s & y).bit_count() for s in blocks):
                    continue
                if any(0 < (s & (x ^ y)) < s for s in blocks):
                    continue
                if not stratified(cols, partition(16, (*cols, x)), x, y):
                    continue
                choices = [c for c in control if c not in cols
                           and all((s & c) in (0, s) for s in blocks)]
                if choices:
                    yield cols, x, y, z, rng.choice(choices)


def attempt(seed, domain="circuit", mode="train"):
    """Try one instrument. Return the placement or None, and screening gaps in order."""
    _require(domain in ("circuit", "optics") and type(seed) is int, "invalid bank")
    _attributes(domain, mode, 16, 6)
    rng = Random(seed)
    bank = DOMAINS[domain].bank(rng, 16, mode)
    if bank is None:
        return None, ()
    base, extra = _library(bank)
    if domain == "optics":
        base = {**extra, **base}
    gaps = []
    options = islice(_candidates(base, extra, rng), 6)
    for cols, x, y, z, control in options:
        a, b, c = (Table(16, (*cols, e)) for e in (x, y, z))
        gaps.append(regret(openings(a, b), openings(a, c)))
        if gaps[-1] <= 0:
            continue
        if rng.randrange(2):
            y, z = z, y
        slot = rng.randrange(7)
        flip = rng.randrange(2)
        definitions = [(base[k][0], base[k][1] ^ rng.randrange(2)) for k in cols]

        def panel(k):
            probe, polarity = extra[k]
            return _panel(bank, [*definitions[:slot], (probe, polarity ^ flip),
                                 *definitions[slot:]])

        f = Family(_panel(bank, definitions), panel(x), panel(y), panel(control), slot)
        result = Placement(f, panel(z))
        _require(regret(*result.check()) == gaps[-1], "physical predictions changed")
        return result, tuple(gaps)
    return None, tuple(gaps)


def generate_placement(seed, *, domain="circuit", mode="train", attempts=2048):
    """Use consecutive bank seeds and return the first qualifying pair of arrangements."""
    _require(type(seed) is int and type(attempts) is int and attempts > 0, "invalid range")
    for code in range(seed, seed+attempts):
        placed, _ = attempt(code, domain, mode)
        if placed is not None:
            return placed
    raise LookupError("no placement conflict found within the requested attempts")

