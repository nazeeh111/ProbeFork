"""Matched instruments where the first k readings conceal a change in name counts.

See tools/depthcheck/README.md for the exact prices and their assumptions.
Generating tables is exponential in k. Computing the prices does not
enumerate a single specimen or decision tree.
"""

from __future__ import annotations

from dataclasses import dataclass

from .completions import EnumerationLimit
from .core import Panel, Table
from .generate import Family
from .realize import circuit, grating
from .unknown import UnknownEpisode


def _alternative(arm):
    if arm not in ("A", "B"):
        raise ValueError("select arrangement A or B")
    return 1 if arm == "A" else 2


@dataclass(frozen=True)
class DepthChallenge:
    """The parity construction with two addresses, a marker and one hidden test.

    Settings after the first repeat the alternative calibration. With the
    default two settings each calibration is equally likely. Setting and name
    are drawn separately and stay fixed through the episode.
    """

    order: int = 2
    settings: int = 2

    def __post_init__(self):
        if any(type(v) is not int or v < 2 for v in (self.order, self.settings)):
            raise ValueError("order and number of settings must be integers at least two")

    @property
    def names(self):
        return (2*self.order+5) << (self.order-1)

    @property
    def budget(self):
        return self.order+1

    @property
    def width(self):
        return 2*self.order+2

    def openings(self, arm):
        """Public wins after each forced first purchase and optimal continuation."""
        choice = _alternative(arm)
        unit = self.settings << (self.order-1)
        best, other = (3*unit, unit) if choice == 1 else (unit, 3*unit)
        return (best,)*self.order+(other,)*self.order+(unit, 2*unit)

    def prices(self):
        """Pair totals include both arrangements and every world exactly once."""
        forced = {arm: self.openings(arm) for arm in ("A", "B")}
        separate = sum(max(row) for row in forced.values())
        shared = max(map(sum, zip(*forced.values(), strict=True)))
        return dict(names=self.names, worlds=2*self.names*self.settings, budget=self.budget,
                    forced=forced, shared=shared, separate=separate, loss=separate-shared)

    def _rows(self):
        k = self.order
        size = 1 << k
        for a in range(size):
            for i in range(2):
                y = i ^ (a.bit_count() & 1)
                yield a, a, 0, i, y, 1-y
        for q in range(size):
            if q.bit_count() % 2:
                for j in range(k):
                    p = q ^ (1 << j)
                    for i in range(2):
                        x = i
                        if q in (1, 2) and p in (0, 3):
                            x = int((q == 1) ^ (p == 0))
                        yield q, p, 0, x, 1-x, 1-x
        for q in range(size):
            if q.bit_count() % 2:
                yield q, q ^ 1, 1, 0, 0, 0

    def joint_table(self, *, max_names=65536):
        """Return ordinary columns, X, Y, Z and the control, in that order."""
        if type(max_names) is not int or max_names < 1:
            raise ValueError("positive name limit required")
        if self.names > max_names:
            raise EnumerationLimit("explicit population too large, use prices() or raise max_names")
        rows = tuple(self._rows())
        columns = tuple(sum(((r[field] >> b) & 1) << i for i, r in enumerate(rows))
                        for field in range(6) for b in range(self.order if field < 2 else 1))
        pairs = (self.order+2) << (self.order-1)
        return Table(self.names, (*columns, (1 << pairs)-1))

    def tables(self, arm, *, max_worlds=131072):
        """Expose only the prediction tables of this arrangement."""
        j = _alternative(arm)
        if type(max_worlds) is not int or max_worlds < 1:
            raise ValueError("positive world limit required")
        if self.names*self.settings > max_worlds:
            raise EnumerationLimit("explicit state too large, use prices() or raise max_worlds")
        all_tests = self.joint_table(max_names=max_worlds//self.settings).columns
        base, extra = all_tests[:-4], all_tests[-4:]
        return (Table(self.names, (*base, extra[0])),) + (
            Table(self.names, (*base, extra[j])),)*(self.settings-1)

    def families(self, device="circuit", *, max_names=512):
        """Compile the two versions on one physical apparatus with separate settings.

        Each Family contains the common and alternative configurations once.
        For more settings episode() repeats the alternative as in tables().
        """
        if device not in ("circuit", "grating"):
            raise ValueError("choose circuit or grating")
        t = self.joint_table(max_names=max_names)
        ordinary = t.columns[:-4]
        x, y, z, control = t.columns[-4:]
        # An unoffered pixel distinguishes duplicate physical masks. All three
        # calibrations of the last installed pixel share its coordinates.
        tag = sum(1 << i for i in range(1, t.n, 2))
        make = circuit if device == "circuit" else grating
        spec, probes = make(Table(t.n, (tag, *ordinary, control, x, y, z)))
        if len(set(map(str, spec["hypotheses"]))) != t.n:
            raise ValueError("coincident physical specimens")
        installed = probes[1:-4]

        def panel(extra):
            chosen = installed+extra
            return Panel.from_dict(dict(**spec, probes=chosen, invert=[0]*len(chosen)))

        base = panel([])
        old, common, a, b = (panel([probe]) for probe in probes[-4:])
        result = tuple(Family(base, common, other, old, len(installed)) for other in (a, b))
        for f in result:
            f.check()
        return result

    def episode(self, arm, setting, row, *, device=None):
        """Play one trial with direct bit tables or live gate and field simulation."""
        if device is None:
            panels = self.tables(arm)
        else:
            i = _alternative(arm)-1
            f = self.families(device)[i]
            panels = (f.left,)+(f.right,)*(self.settings-1)
        return UnknownEpisode(panels, setting, row, self.budget, target="specimen")
