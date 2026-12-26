"""A three-purchase neural policy with fixed-triple witness counts.

The supplied parameters are the first Joint seed, trained on size-16,
five-test menus. A separate deterministic report certifies any conclusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from importlib.resources import files
import json
from math import exp, fsum

from .core import Observation, Table, _index, prove
from .selector import sumprod

VIEWS = ("joint", "marginal", "total")


def _mass_and_hits(table, cell):
    """Mass and total successful (row, third test) combinations."""
    n = cell.bit_count()
    if n < 2:
        # Include all unpurchased tests, even those now constant.
        return n, n*(table.m-2)
    total = 0
    for col in table.columns:
        one = (cell & col).bit_count()
        total += int(one == 1) + int(n-one == 1)
    return n, total


@dataclass(frozen=True)
class BatchCells:
    """Four possible two-answer cells, in order 00, 01, 10, 11."""

    mass: tuple[int, ...]
    hits: tuple[int, ...]

    def best_final(self):
        """Best third-test count conditional on having bought the first two."""
        return tuple(n if n <= 2 else int(h > 0) for n, h in zip(self.mass, self.hits, strict=True))


def batch_cells(table: Table, j: int, a: int) -> BatchCells:
    """Summarize fixed triples containing two specified tests on distinct words."""
    if len(table.blocks) != table.n or table.m < 3:
        raise ValueError("expected distinct full responses and at least three tests")
    if not _index(j, table.m) or not _index(a, table.m) or j == a:
        raise ValueError("expected two different test indices")
    return _group(table, j, a)


def _group(table, j, a):
    x, y = table.columns[j], table.columns[a]
    pairs = [_mass_and_hits(table, u & v)
             for u in (table.full ^ x, x) for v in (table.full ^ y, y)]
    n, h = zip(*pairs, strict=True)
    return BatchCells(n, h)


def batch_openings(table: Table):
    """Forced-opening success counts from fixed triples. No fitted model is used."""
    if len(table.blocks) != table.n or table.m < 3:
        raise ValueError("expected distinct full responses and at least three tests")
    out = []
    for j in range(table.m):
        best = [0, 0]
        for a in range(table.m):
            if j == a:
                continue
            value = _group(table, j, a).best_final()
            for b in (0, 1):
                best[b] = max(best[b], sum(value[2*b:2*b+2]))
        out.append(sum(best))
    return tuple(out)


@cache
def _weights():
    path = files("probefork").joinpath("data", "binding.json")
    data = json.loads(path.read_text(encoding="utf8"))
    if data["format"] != "probefork-binding-v1" or data["seed"] != 23101:
        raise ValueError("unexpected binding policy file")
    return data["parameters"]


def _hidden(name, values):
    data = _weights()
    w, b = data[name+".weight"], data[name+".bias"]
    logits = (sumprod(row, values) + offset for row, offset in zip(w, b, strict=True))
    return [z/(1+exp(-z)) if z >= 0 else z*exp(z)/(1+exp(z)) for z in logits]


def _score(name, values):
    return sumprod(_weights()[name+".weight"][0], values)


def _size(n):
    return n/(n+1), n/(n+4)


def _cell(n, h, t):
    return *_size(n), h/(1+h), h/(2*t)


def _aggregate(rows):
    return tuple(map(fsum, zip(*rows, strict=True)))


class BindingSelector:
    """Use the fixed three-test policy with an optional intervention at the root.

    Joint supplies the association between each witness and both answers.
    Marginal supplies the total per single answer. Total retains only the
    sum across the four possibilities. The policy always knows cell sizes.
    """

    def __init__(self, table: Table, view="joint"):
        if len(table.blocks) != table.n or table.m < 3:
            raise ValueError("expected distinct full responses and at least three tests")
        if view not in VIEWS:
            raise ValueError("choose joint, marginal or total")
        self.table, self.view = table, view
        self._logits = lru_cache(maxsize=2048)(self._compute)
        self._encode = lru_cache(maxsize=4096)(_hidden)

    def _opening(self, j):
        table = self.table
        t = table.m - 2
        first = [[], []]
        for a in range(table.m):
            if a == j:
                continue
            pair = _group(table, j, a)
            total = sum(pair.hits)
            for b in (0, 1):
                encoded = []
                for c in (0, 1):
                    i = 2*b+c
                    n = pair.mass[i]
                    h = pair.hits[i] if self.view == "joint" else n*total/table.n
                    if self.view == "total":
                        row = sum(pair.mass[2*b:2*b+2])*total/table.n
                        col = sum(pair.mass[c::2])*total/table.n
                    else:
                        row = sum(pair.hits[2*b:2*b+2])
                        col = sum(pair.hits[c::2])
                    values = (*_cell(n, h, t), row/(4*t), col/(4*t), total/(8*t))
                    encoded.append(self._encode("cell", values))
                first[b].append(self._encode("follow", _aggregate(encoded)))
        score = 0.
        for branch in first:
            pooled = tuple(v/(table.m-1) for v in _aggregate(branch))
            score += _score("opening.2", self._encode("opening.0", pooled))
        return score

    def _compute(self, live, remaining):
        table = self.table
        answer = []
        for j, col in enumerate(table.columns):
            if remaining == 3:
                value = self._opening(j)
            else:
                value = 0.
                for branch in (live & ~col, live & col):
                    if remaining == 2:
                        mass, count = _mass_and_hits(table, branch)
                        inputs = _cell(mass, count, table.m-2)
                        value += _score("middle.2", self._encode("middle.0", inputs))
                    else:
                        compressed = self._encode("end.0", _size(branch.bit_count()))
                        value += _score("end.2", compressed)
            answer.append(round(1_000_000*value))
        return tuple(answer)

    def logits(self, live, remaining):
        """Return integer millionths in test order. Apply the legal mask separately."""
        if type(remaining) is not int or not 1 <= remaining <= 3:
            raise ValueError("use one through three remaining purchases")
        if type(live) is not int or not 0 < live <= self.table.full:
            raise ValueError("invalid candidate set")
        if remaining == 3 and live != self.table.full:
            raise ValueError("opening is defined on the initial support")
        return self._logits(live, remaining)

    def choose(self, live: int, remaining: int) -> int | None:
        if type(remaining) is not int or not 0 <= remaining <= 3:
            raise ValueError("expected the three-test horizon")
        if type(live) is not int or not 0 < live <= self.table.full:
            raise ValueError("invalid candidate set")
        if not remaining or live.bit_count() <= 1:
            return None
        scores = self.logits(live, remaining)
        return max(self.table.splitters(live), key=scores.__getitem__)

    def __call__(self, obs: Observation):
        if self.table != obs.table or len(obs.history)+obs.remaining != 3:
            raise ValueError("expected this instrument and a three-test deadline")
        step = self.choose(obs.live, obs.remaining)
        return prove(obs.table, obs.history) if step is None else step
