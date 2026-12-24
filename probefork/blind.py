"""Measurement choice when the setting of a known instrument pair is hidden.

The referee can interpret a measurement once the controller stops. No
reward, free reading, certification status or signal on a hypothetical
history is released while the experiment is in progress.
"""

from __future__ import annotations

from dataclasses import dataclass

from .core import History, Panel, Table, _index, _measurements, prove
from .core import Result, verify
from .feedback import VIEWS, FeedbackOracle
from .implicit import _pack_columns


def _message(table: Table, live: int, view: str, arm: int):
    """Message from the actual setting. Purchased counts are derivable."""
    if view == "known":
        return (arm,)
    if view == "raw":
        return ()
    if view == "mask":
        return table.splitters(live)
    if view == "counts":
        return tuple(val for col in table.columns
                     for val in ((live & ~col).bit_count(), (live & col).bit_count()))
    raise ValueError("unknown observation channel")


@dataclass(frozen=True)
class BlindObservation:
    """The possible tables and the full public record, including earlier messages.

    Message i is the signal *before* purchase i. The last one at a live
    decision refers to the current history. Counts include constant tests.
    These include previously measured positions, whose values and sizes
    are already implied by the transcript and any unmeasured count pair.
    """

    tables: tuple[Table, Table]
    history: History
    view: str
    messages: tuple[tuple[int, ...], ...]
    remaining: int

    @property
    def available(self):
        occupied = {j for j, _ in self.history}
        return tuple(j for j in range(self.tables[0].m) if j not in occupied) if self.remaining else ()

    @property
    def live(self) -> tuple[int, int]:
        """Two version spaces. Zero means the corresponding setting is impossible."""
        a, b = self.tables
        if (a.n, a.m) != (b.n, b.m) or self.view not in VIEWS:
            raise ValueError("incompatible menus or view")
        history = tuple(_measurements(self.history, a.m))
        if type(self.remaining) is not int or not 0 <= self.remaining <= a.m-len(history):
            raise ValueError("invalid budget")
        if type(self.messages) is not tuple or len(self.messages) != len(history) + bool(self.remaining):
            raise ValueError("incomplete public record")
        if any(type(msg) is not tuple or any(type(y) is not int for y in msg)
               for msg in self.messages):
            raise ValueError("invalid message")
        spaces = [a.full, b.full]
        for i, msg in enumerate(self.messages):
            for arm, table in enumerate(self.tables):
                if not spaces[arm]:
                    continue
                if _message(table, spaces[arm], self.view, arm) != msg:
                    spaces[arm] = 0
                elif i < len(history):
                    j, answer = history[i]
                    col = table.columns[j]
                    spaces[arm] &= col if answer else ~col
        if not any(spaces):
            raise ValueError("no setting supports this public record")
        return spaces[0], spaces[1]

    @property
    def possible(self):
        return tuple(bool(live) for live in self.live)


class BlindEpisode:
    """One experiment on one of two menus. Only give observe() to the policy.

    Use two physical panels for simulation or two tables for exact replay.
    Each panel has the same number of indexed choices and possible names.
    Classes of equal complete words count as conclusive diagnoses.
    """

    def __init__(self, left: Panel | Table, right: Panel | Table, arm: int, row: int,
                 budget: int, *, view="raw"):
        if type(left) not in (Panel, Table) or type(right) is not type(left):
            raise ValueError("expected two panels or two tables")
        if view not in VIEWS or not _index(arm, 2):
            raise ValueError("invalid view or arm")
        panels = (left, right)
        self._panel = Panel(panels[arm]._json) if type(left) is Panel else None
        a, b = (p.compile() if type(p) is Panel else Table(p.n, p.columns) for p in panels)
        if (a.n, a.m) != (b.n, b.m) or not _index(row, a.n):
            raise ValueError("incompatible menus or hidden candidate")
        if type(budget) is not int or not 1 <= budget <= a.m:
            raise ValueError("expected a positive budget no greater than the menu width")
        self._tables = a, b
        self._arm, self._row, self._budget = arm, row, budget
        self._actual = self._tables[arm]
        self._view = view
        self._history = ()
        self._messages = (_message(self._actual, self._actual.full, view, arm),)
        self._live = self._actual.full
        self._done = False

    def observe(self) -> BlindObservation:
        menus = tuple(Table(t.n, t.columns) for t in self._tables)
        return BlindObservation(
            menus, self._history, self._view, self._messages,
            self._budget - len(self._history),
        )

    def step(self, action: int | None):
        """A test consumes one purchase. None ends the experiment and calls the reader."""
        if self._done:
            raise RuntimeError("already submitted")
        if action is not None:
            if not _index(action, self._actual.m) or action in dict(self._history):
                raise ValueError("unavailable measurement")
            bit = self._actual.read(self._row, action)
            if self._panel is not None and self._panel.read(self._row, action) != bit:
                raise RuntimeError("physical and compiled responses disagree")
            self._history += ((action, bit),)
            col = self._actual.columns[action]
            self._live &= col if bit else ~col
            if len(self._history) < self._budget:
                self._messages += (_message(self._actual, self._live, self._view, self._arm),)
                return None
        self._done = True
        evidence = prove(self._actual, self._history)
        valid = verify(self._actual, self._history, evidence, budget=self._budget)
        positive = evidence.verdict != "unresolved"
        return evidence, Result(
            valid, int(positive) if valid else -1, len(self._history), positive and not valid
        )


def blind_action(obs: BlindObservation, oracle: FeedbackOracle | None = None) -> int | None:
    """Optimal action at equal prior. Use a persistent oracle to reuse search between episodes."""
    if oracle is None:
        oracle = FeedbackOracle(*obs.tables, classes=True)
    if oracle.tables != obs.tables:
        raise ValueError("policy bound to a different public menu")
    return oracle.choose(obs.remaining, obs.history, view=obs.view, arms=obs.possible)


def alias_pair(order: int, multiplicity: int, *, guarded=False,
               limit: int = 4096) -> tuple[Table, Table]:
    """Mask versus count witness with repeated complete responses.

    Four full signatures per context and routing bit. The first signature
    has multiplicity W. Classes are the same on both arms. The output is
    small and explicit. With guards, eight additional names preclude a
    match by column permutations and independent bit flips.
    """
    if (type(order) is not int or order < 1 or type(multiplicity) is not int or multiplicity < 1
            or type(limit) is not int or limit < 1):
        raise ValueError("expected positive integer order, multiplicity and expansion limit")
    if type(guarded) is not bool or (guarded and order < 4):
        raise ValueError("guarded aliases require order at least four")
    if order > limit.bit_length() or ((multiplicity+3) << order) + 8*guarded > limit:
        raise ValueError("too many names to expand at the specified limit")
    choices = (("100", "010", "011", "001"), ("110", "101", "000", "001"))
    words = []
    e = order + 2 + 2*guarded
    for context in range(1 << (order - 1)):
        for p, codes in enumerate(choices):
            last = p ^ (context.bit_count() & 1)
            for i, code in enumerate(codes):
                values = sum(int(b) << j for j, b in enumerate(code))
                word = context | (values << (order - 1)) | (last << e)
                words.extend([word] * (multiplicity if i == 0 else 1))
    changed = (1 << len(words)) - 1
    if guarded:
        for c in range(3):
            anchor = c | (12 << (order - 1))
            words.extend((anchor, anchor | (1 << e)))
            if c < 2:
                words.append(anchor | (1 << (e-1)))
    cols = _pack_columns(words, e + 1)
    left = Table(len(words), cols)
    right = Table(left.n, (*cols[:-1], changed ^ cols[-1]))
    return left, right
