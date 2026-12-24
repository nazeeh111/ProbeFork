"""Observable predictions, hidden execution, and proof-carrying reports.

Bit i in a column denotes the reading predicted by hypothesis i. There is
no label to look up in the verifier. It reconstructs the remaining set from
the public predictions and the measurements actually made.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
from math import log2
from typing import Literal

from .domains import circuit, optics
from .domains.recorded import airfoil, iras

DOMAINS = {"circuit": circuit, "optics": optics, "airfoil": airfoil, "iras": iras}
History = tuple[tuple[int, int], ...]
Verdict = Literal["identified", "ambiguous", "unresolved"]


def indices(mask: int) -> tuple[int, ...]:
    """Increasing indices of the set bits of a nonnegative integer."""
    if type(mask) is not int or mask < 0:
        raise ValueError("expected a nonnegative integer")
    items = []
    while mask:
        bit = mask & -mask
        items.append(bit.bit_length() - 1)
        mask ^= bit
    return tuple(items)


def _index(i: int, size: int) -> bool:
    return type(i) is int and 0 <= i < size


def _measurements(history: History, width: int) -> Iterator[tuple[int, int]]:
    """Validate before unpacking. Mappings, bytes and sets can also yield two integers."""
    if type(history) not in (list, tuple) and not isinstance(history, Iterator):
        raise ValueError("expected a sequence or iterator of measurements")
    seen = set()
    for item in history:
        if type(item) not in (list, tuple) or len(item) != 2:
            raise ValueError("expected a measurement pair")
        j, bit = item
        if not _index(j, width) or not _index(bit, 2) or j in seen:
            raise ValueError("invalid or repeated measurement")
        seen.add(j)
        yield j, bit


def partition(n: int, columns: tuple[int, ...]) -> tuple[int, ...]:
    """Indistinguishability classes, as disjoint bit masks in numeric order."""
    blocks = [(1 << n) - 1]
    for col in columns:
        new = []
        for mask in blocks:
            yes = mask & col
            if yes and yes != mask:
                new.append(yes)
                new.append(mask ^ yes)
            else:
                new.append(mask)
        blocks = new
        if len(blocks) == n:
            break
    return tuple(sorted(blocks))


@dataclass(frozen=True)
class Table:
    """A public binary response model with uniform prior over n candidates."""

    n: int
    columns: tuple[int, ...]

    def __post_init__(self):
        if type(self.n) is not int or self.n < 1:
            raise ValueError("empty hypothesis space")
        object.__setattr__(self, "columns", tuple(self.columns))
        if any(not _index(col, 1 << self.n) for col in self.columns):
            raise ValueError("invalid response bit mask")

    @property
    def m(self) -> int:
        return len(self.columns)

    @property
    def full(self) -> int:
        return (1 << self.n) - 1

    @property
    def blocks(self) -> tuple[int, ...]:
        return partition(self.n, self.columns)

    def limits(self) -> dict[str, float]:
        """Uniform-prior limits after all probes, including residual bits."""
        sizes = [b.bit_count() for b in self.blocks]
        return {
            "map": len(sizes) / self.n,
            "unique": sizes.count(1) / self.n,
            "entropy_bits": sum(s * log2(s) for s in sizes) / self.n,
        }

    def read(self, row: int, probe: int) -> int:
        if not _index(row, self.n) or not _index(probe, self.m):
            raise ValueError("unknown row or probe")
        return self.columns[probe] >> row & 1

    def splitters(self, live: int) -> tuple[int, ...]:
        return tuple(j for j, c in enumerate(self.columns) if 0 < (live & c) < live)

    def survivors(self, history: History) -> int:
        live = self.full
        for j, bit in _measurements(history, self.m):
            col = self.columns[j]
            live &= col if bit else ~col
            if not live:
                raise ValueError("observations contradict the candidate library")
        return live

    def rows(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(c >> i & 1 for c in self.columns) for i in range(self.n))


@dataclass(frozen=True)
class Panel:
    """Snapshot of a public, executable apparatus. No seed, truth or answers."""

    _json: str

    @classmethod
    def from_dict(cls, data: dict) -> Panel:
        if set(data) != {"domain", "apparatus", "hypotheses", "probes", "invert"}:
            raise ValueError("invalid panel fields")
        if data["domain"] not in DOMAINS:
            raise ValueError("unknown domain")
        if not data["hypotheses"] or len(data["invert"]) != len(data["probes"]):
            raise ValueError("inconsistent panel dimensions")
        if any(not _index(x, 2) for x in data["invert"]):
            raise ValueError("polarities must be integer bits")
        return cls(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False))

    def as_dict(self) -> dict:
        """An independent copy is safe to hand to a policy."""
        return json.loads(self._json)

    def compile(self) -> Table:
        data = self.as_dict()
        model = DOMAINS[data["domain"]]
        hs = data["hypotheses"]
        cols = tuple(
            sum((model.measure(data["apparatus"], h, p) ^ inv) << i for i, h in enumerate(hs))
            for p, inv in zip(data["probes"], data["invert"], strict=True)
        )
        return Table(len(hs), cols)

    def read(self, row: int, probe: int) -> int:
        data = self.as_dict()
        if not _index(row, len(data["hypotheses"])) or not _index(probe, len(data["probes"])):
            raise ValueError("unknown row or probe")
        model = DOMAINS[data["domain"]]
        return (
            model.measure(data["apparatus"], data["hypotheses"][row], data["probes"][probe])
            ^ data["invert"][probe]
        )


@dataclass(frozen=True)
class Report:
    """Claim, complete surviving set and, for unresolved cases, a separator."""

    verdict: Verdict
    candidates: tuple[int, ...]
    separator: int | None = None


def prove(table: Table, history: History) -> Report:
    """Deterministic interpreter. Used explicitly in the selection track."""
    live = table.survivors(history)
    ids = indices(live)
    if len(ids) == 1:
        return Report("identified", ids)
    separating = table.splitters(live)
    if separating:
        return Report("unresolved", ids, separating[0])
    return Report("ambiguous", ids)


def verify(table: Table, history: History, report: Report, *, budget: int) -> bool:
    """Verify a logical implication given a trusted transcript.

    This function does not authenticate an externally supplied observation.
    Episode holds the authoritative history for interactive scoring.
    """
    if type(history) not in (tuple, list):
        return False
    if type(budget) is not int or budget < 0 or len(history) > budget:
        return False
    if (
        type(report) is not Report
        or type(report.verdict) is not str
        or type(report.candidates) is not tuple
        or not 1 <= len(report.candidates) <= table.n
        or any(not _index(i, table.n) for i in report.candidates)
    ):
        return False
    try:
        live = table.survivors(history)
    except (ValueError, TypeError):
        return False
    if tuple(sorted(report.candidates)) != indices(live):
        return False
    if report.verdict == "unresolved":
        j = report.separator
        return _index(j, table.m) and 0 < (live & table.columns[j]) < live
    if report.separator is not None:
        return False
    if report.verdict == "identified":
        return live.bit_count() == 1
    if report.verdict == "ambiguous":
        return live.bit_count() > 1 and all((live & c) in (0, live) for c in table.columns)
    return False


@dataclass(frozen=True)
class Result:
    valid: bool
    reward: int
    spent: int
    unjustified: bool


@dataclass(frozen=True)
class Observation:
    """Policy input. All quantities follow from the public transcript."""

    table: Table
    history: History
    remaining: int

    @property
    def live(self) -> int:
        return self.table.survivors(self.history)

    @property
    def available(self) -> tuple[int, ...]:
        used = {j for j, _ in self.history}
        return tuple(j for j in range(self.table.m) if j not in used) if self.remaining else ()


class Episode:
    """Trusted driver. Untrusted policy code receives Observation only."""

    def __init__(self, panel: Panel, row: int, budget: int):
        self._panel = panel
        self._table = panel.compile()
        if not _index(row, self._table.n):
            raise ValueError("truth outside library")
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid budget")
        self._row = row
        self._budget = budget
        self._history: History = ()
        self._done = False

    def observe(self) -> Observation:
        # Never hand the referee's own Table object to the policy.
        table = Table(self._table.n, self._table.columns)
        return Observation(table, self._history, self._budget - len(self._history))

    def measure(self, probe: int) -> Observation:
        if self._done:
            raise RuntimeError("episode already submitted")
        if not _index(probe, self._table.m) or probe not in self.observe().available:
            raise ValueError("probe not available")
        value = self._panel.read(self._row, probe)
        if value != self._table.read(self._row, probe):
            raise RuntimeError("simulator and compiled response disagree")
        self._history += ((probe, value),)
        return self.observe()

    def submit(self, report: Report) -> Result:
        if self._done:
            raise RuntimeError("episode already submitted")
        self._done = True
        valid = verify(self._table, self._history, report, budget=self._budget)
        claimed = (
            type(report) is Report
            and type(report.verdict) is str
            and report.verdict in ("identified", "ambiguous")
        )
        return Result(
            valid, int(claimed) if valid else -1, len(self._history), claimed and not valid
        )
