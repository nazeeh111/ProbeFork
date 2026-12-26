"""One specimen, one unknown instrument setting and an explicit proof obligation.

Rows are aligned across settings. Only the transcript and the publicly
allowed settings are available to an agent. A setting's prior probability
does not depend on the specimen. The three objectives differ at submission.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import combinations

from .core import (History, Panel, Report, Result, Table, _index, indices, prove, verify)
from .implicit import _pack_columns
from .oracle import Oracle, Value
from .realize import circuit, grating

TARGETS = ("assisted", "specimen", "joint")
EVEN = tuple(sorted(combinations(range(4), 2), key=lambda s: sum(1 << j for j in s)))


def _menus(tables):
    if type(tables) is not tuple or not tables or any(type(t) is not Table for t in tables):
        raise ValueError("provide a nonempty tuple of response tables")
    first = tables[0]
    if any((t.n, t.m) != (first.n, first.m) for t in tables):
        raise ValueError("align the names and test indices across settings")
    return first.n, first.m


def _selected(size, allowed):
    group = tuple(range(size)) if allowed is None else allowed
    if (type(group) is not tuple or not group or any(not _index(i, size) for i in group)
            or tuple(sorted(set(group))) != group):
        raise ValueError("provide increasing indices of possible settings")
    return group


def _stack(tables):
    n, m = _menus(tables)
    return Table(n*len(tables), tuple(
        sum(t.columns[j] << (s*n) for s, t in enumerate(tables)) for j in range(m)
    ))


@dataclass(frozen=True)
class UnknownObservation:
    """World index i encodes (settings[i // names], i % names)."""

    table: Table
    settings: tuple[int, ...]
    target: str
    history: History
    remaining: int

    @property
    def names(self):
        return self.table.n // len(self.settings)

    @property
    def live(self):
        return self.table.survivors(self.history)

    @property
    def available(self):
        used = {j for j, _ in self.history}
        return tuple(j for j in range(self.table.m) if j not in used) if self.remaining else ()

    def worlds(self):
        return tuple((self.settings[i // self.names], i % self.names) for i in indices(self.live))

    def specimens(self):
        return tuple(sorted({i for _, i in self.worlds()}))

    def prove(self):
        """Report all surviving worlds, even when asking only for the specimen."""
        return prove(self.table, self.history)

    def identifiables(self):
        """Which names could have conclusive specimen evidence after all tests?"""
        out = set()
        live = self.live
        for part in self.table.blocks:
            if part & live:
                names = {i % self.names for i in indices(part)}
                if len(names) == 1:
                    out.update(names)
        return tuple(sorted(out))

def _assisted(live, names, size):
    mask = (1 << names)-1
    return sum(((live >> (s*names)) & mask).bit_count() == 1 for s in range(size))


class UnknownOracle:
    """Plan on public worlds. Values sum over all settings and specimens.

    A specimen goal requires one common name. A joint goal requires one
    class of identical full words. The assisted comparison awards one
    success per setting where exactly one possible name remains there.
    """

    def __init__(self, tables: tuple[Table, ...], *, target="joint"):
        n, _ = _menus(tables)
        if target not in TARGETS:
            raise ValueError("unknown diagnosis target")
        self.names = n
        self.size = len(tables)
        self.table = _stack(tables)
        self.target = target
        name_blocks = tuple(sum(1 << (s*n+i) for s in range(self.size)) for i in range(n))
        self._rules = Oracle(self.table, target=name_blocks if target == "specimen" else None)
        self._value = cache(self._solve)

    @classmethod
    def from_observation(cls, obs: UnknownObservation):
        n, t = obs.names, obs.table
        if n*len(obs.settings) != t.n:
            raise ValueError("incompatible world counts")
        full = (1 << n)-1
        return cls(tuple(Table(n, tuple((col >> (s*n)) & full for col in t.columns))
                         for s in range(len(obs.settings))), target=obs.target)

    def _check(self, budget, live):
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid budget")
        s = self.table.full if live is None else live
        if type(s) is not int or not 0 < s <= self.table.full:
            raise ValueError("invalid live set")
        return s

    def now(self, live):
        """Count successes on a verified submission after this history."""
        s = self._check(0, live)
        if self.target == "assisted":
            return _assisted(s, self.names, self.size)
        return s.bit_count() if self._rules.certified(s) else 0

    def _force(self, s, left, col):
        yes = s & col
        return self._value(yes, left-1) + self._value(s ^ yes, left-1) + Value(0, -s.bit_count())

    def _solve(self, s, left):
        if not s:
            return Value(0, 0)
        if self.target != "assisted":
            return self._rules.value(left, s)
        best = Value(_assisted(s, self.names, self.size), 0)
        if left and best.solved < s.bit_count():
            for j in self.table.splitters(s):
                best = max(best, self._force(s, left, self.table.columns[j]))
        return best

    def value(self, budget, live=None):
        return self._value(self._check(budget, live), budget)

    def q(self, budget, live=None):
        """Values after buying a specified index, including constant readings."""
        s = self._check(budget, live)
        if not budget:
            raise ValueError("no purchases left")
        return tuple(self._force(s, budget, col) for col in self.table.columns)

    def choose(self, budget, live=None):
        best = self.value(budget, live)
        return self.q(budget, live).index(best) if best.neg_cost else None

class UnknownEpisode:
    """Only hand the result of observe() or measure() to the policy.

    The scene and the optional public group are fixed before the specimen
    draw. Supplying row and setting is for reproducible evaluation. The
    submitted world report is checked against the private transcript.
    """

    def __init__(self, panels, setting, row, budget, *, allowed=None, target="joint"):
        panels = tuple(panels)
        if any(type(p) not in (Panel, Table) for p in panels):
            raise ValueError("use panels for physical execution or tables for exact replay")
        ts = tuple(p.compile() if type(p) is Panel else p for p in panels)
        n, _ = _menus(ts)
        group = _selected(len(ts), allowed)
        if not _index(setting, len(ts)) or setting not in group or not _index(row, n):
            raise ValueError("world outside the public group")
        if type(budget) is not int or budget < 0 or target not in TARGETS:
            raise ValueError("invalid budget or target")
        self._panels = panels
        self._table = _stack(tuple(ts[k] for k in group))
        self._group, self._target = group, target
        self._setting, self._row = setting, row
        self._truth = group.index(setting)*n + row
        self._history: History = ()
        self._budget = budget
        self._done = False

    def observe(self):
        public = Table(self._table.n, self._table.columns)
        return UnknownObservation(public, self._group, self._target, self._history,
                                  self._budget-len(self._history))

    def measure(self, j):
        if self._done:
            raise RuntimeError("episode already submitted")
        if not _index(j, self._table.m) or j not in self.observe().available:
            raise ValueError("test unavailable")
        bit = self._panels[self._setting].read(self._row, j)
        if bit != self._table.read(self._truth, j):
            raise RuntimeError("simulator and public predictions disagree")
        self._history += ((j, bit),)
        return self.observe()

    def submit(self, report: Report):
        if self._done:
            raise RuntimeError("episode already submitted")
        self._done = True
        ok = verify(self._table, self._history, report, budget=self._budget)
        if not ok:
            claim = (type(report) is Report and type(report.verdict) is str
                     and report.verdict in ("identified", "ambiguous"))
            return Result(False, -1, len(self._history), claim)
        if self._target == "joint":
            success = report.verdict != "unresolved"
        elif self._target == "specimen":
            success = len(self.observe().specimens()) == 1
        else:
            success = sum(s == self._setting for s, _ in self.observe().worlds()) == 1
        return Result(True, int(success), len(self._history), False)

def label_tables(budget=3) -> tuple[Table, ...]:
    """All six settings with four labels and one uncertain parity test.

    A name is an ordinary binary word and a label. The label is drawn from
    the indicated pair at even context parity, or its complement at odd.
    Test budget-2 alone may change between settings. Use the formulas in
    the accompanying study instead of expanding very large instances.
    """
    if type(budget) is not int or not 3 <= budget <= 14:
        raise ValueError("explicit tables support budgets three through fourteen")
    count = 1 << (budget-2)
    tables = []
    for even in EVEN:
        words = [x + count*((x.bit_count() + (j not in even)) % 2) + (2*count << j)
                 for j in range(4) for x in range(count)]
        tables.append(Table(len(words), _pack_columns(words, budget+3)))
    return tuple(tables)


def label_groups(bits=0) -> tuple[tuple[int, ...], ...]:
    """Disclose membership of the first b labels in the even pair."""
    if type(bits) is not int or bits not in range(4):
        raise ValueError("use zero through three local bits")
    bins = {}
    for i, even in enumerate(EVEN):
        msg = tuple(j in even for j in range(bits))
        bins.setdefault(msg, []).append(i)
    return tuple(tuple(g) for g in bins.values())


def label_panels(budget=3, *, device="circuit") -> tuple[Panel, ...]:
    """A common library and apparatus with one configurable input or detector."""
    if type(budget) is not int or not 3 <= budget <= 7:
        raise ValueError("physical examples support three through seven purchases")
    if device not in ("circuit", "grating"):
        raise ValueError("choose circuit or grating")
    tables = label_tables(budget)
    first = tables[0]
    slot = budget-2
    common = first.columns[:slot] + first.columns[slot+1:]
    union = Table(first.n, (*common, *(t.columns[slot] for t in tables)))
    if device == "circuit":
        spec, probes = circuit(union)
    else:
        # All six selectable pixels use the same reference-free comparator.
        spec, scans = grating(Table(first.n, (*union.columns, 0, 0, 0)))
        probes = scans[:-3]
    old = probes[:len(common)]
    panels = tuple(Panel.from_dict(dict(**spec, invert=[0]*first.m,
                                        probes=old[:slot]+[probe]+old[slot:]))
                   for probe in probes[len(common):])
    if tuple(p.compile() for p in panels) != tables:
        raise RuntimeError("panel realization mismatch")
    return panels
