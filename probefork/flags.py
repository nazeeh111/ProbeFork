"""An addressed sensor family separating adaptive proof from adaptive guessing."""

from __future__ import annotations

from dataclasses import dataclass

from .completions import EnumerationLimit
from .core import Panel, Table, _index
from .generate import Family
from .realize import circuit, grating


@dataclass(frozen=True)
class FlagChallenge:
    """Each address has a target pair and two distractors marked by its own test."""

    order: int = 3

    def __post_init__(self):
        if type(self.order) is not int or self.order < 2:
            raise ValueError("at least two address bits required")

    @property
    def names(self):
        return 4 << self.order

    @property
    def width(self):
        """Address bits, one auxiliary bit, one flag per address, and sensor e."""
        return self.order+2+(1 << self.order)

    def read(self, row, test, version):
        """Version 0 is X, 1 is Y and 2 is Z. Read without building a table."""
        if (not _index(row, self.names) or not _index(test, self.width)
                or not _index(version, 3)):
            raise ValueError("invalid specimen, measurement or sensor version")
        a, kind = divmod(row, 4)
        k = self.order
        if test < k:
            return (a >> test) & 1
        if test == k:
            return int(kind == 3)
        if test < self.width-1:
            return int(kind >= 2 and test == k+1+a)
        bit, parity = kind & 1, a.bit_count() & 1
        if kind >= 2:
            return parity ^ bit ^ int(version != 0)
        return bit if version == 0 else bit ^ parity ^ int(version == 2)

    def families(self, device="circuit", *, max_names=512):
        """Build one physical instrument with three settings and a matched control."""
        if device not in ("circuit", "grating"):
            raise ValueError("choose circuit or grating")
        if type(max_names) is not int or max_names < 1:
            raise ValueError("positive specimen limit required")
        if self.names > max_names:
            raise EnumerationLimit("use symbolic readings or increase max_names")
        n, e = self.names, self.width-1

        def column(j, s):
            return sum(self.read(i, j, s) << i for i in range(n))

        base = tuple(column(j, 0) for j in range(e))
        control = sum(((i >> 2).bit_count() & 1) << i for i in range(n))
        versions = tuple(column(e, s) for s in range(3))
        compiler = circuit if device == "circuit" else grating
        spec, tests = compiler(Table(n, (*base, control, *versions)))
        if len({str(h) for h in spec["hypotheses"]}) != n:
            raise ValueError("physically coincident names")

        def panel(extras):
            probes = tests[:e]+extras
            return Panel.from_dict(dict(**spec, probes=probes, invert=[0]*len(probes)))

        old = panel([])
        unchanged, x, y, z = (panel([probe]) for probe in tests[e:])
        out = tuple(Family(old, x, other, unchanged, e) for other in (y, z))
        for pair in out:
            pair.check()
        return out

    def groups(self, readings):
        """Consistent target pairs of each parity, distractor names and markers."""
        k = self.order
        mask = sum(1 << j for j in readings if j < k)
        bits = sum(1 << j for j in readings if j < k and readings[j])
        count = 1 << (k-mask.bit_count())
        marks = {j-k-1 for j, v in readings.items() if k < j < self.width-1 and v}
        if marks:
            possible = len(marks) == 1 and next(iter(marks)) & mask == bits
            return 0, 0, int(possible)*(1 if k in readings else 2), 0
        excluded = sum(k < j < self.width-1 and ((j-k-1) & mask) == bits for j in readings)
        distractors = (count-excluded)*(1 if k in readings else 2)
        even = odd = 0
        if readings.get(k, 0) == 0:
            even = count//2 if count > 1 else int(bits.bit_count() % 2 == 0)
            odd = count-even
        return even, odd, distractors, 0
