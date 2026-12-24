"""Exact arithmetic for the learned witness reader on noiseless transcripts."""

from __future__ import annotations

from fractions import Fraction
from importlib.resources import files
from itertools import combinations
import json
from math import ceil

from .core import History, Observation, Report, Table


class Witness:
    """Four learned scalars and a logical aggregation rule.

    The bundled weights are those of seed 101. All operations affecting
    a decision use exact rational arithmetic. The referee grades the
    resulting proposal independently. See experiments/WITNESS.md.
    """

    def __init__(self, weights=None):
        if weights is None:
            path = files("probefork").joinpath("data", "reader.json")
            weights = json.loads(path.read_text(encoding="utf8"))["weights"]
        self.weights = tuple(Fraction(x) for x in weights)
        if len(self.weights) != 4:
            raise ValueError("expected four threshold weights")

    @property
    def width(self) -> int:
        """Largest width satisfying all four strict certificate inequalities."""
        a, b, c, d = self.weights
        if min(a, b, c, d) <= 0:
            return 0
        return max(0, ceil(min(8 * b / a, 8 * c / d)) - 1)

    def read(self, table: Table, history: History, *, allow_extrapolation: bool = False) -> Report:
        if table.n < 2 or not table.m:
            raise ValueError("expected at least two candidates and one test")
        if table.m > self.width and not allow_extrapolation:
            raise ValueError(f"no weight certificate beyond {self.width} tests")
        measured = set()
        for j, x in history:
            if (
                type(j) is not int
                or not 0 <= j < table.m
                or j in measured
                or type(x) is not int
                or x not in (0, 1)
            ):
                raise ValueError("malformed transcript")
            measured.add(j)
        # The common positive factor 6 / width can be removed before comparing.
        a, b, c, d = self.weights
        words = table.rows()
        u = [a * table.m - 8 * b * sum(w[j] != x for j, x in history) for w in words]
        ids = tuple(i for i, x in enumerate(u) if x >= 0)
        multiple = sorted(u)[-2]

        def value(i, j):
            distance = sum(x != y for x, y in zip(words[i], words[j], strict=True))
            return min(u[i], u[j], 8 * c * distance - d * table.m)

        different = max(value(i, j) for i, j in combinations(range(table.n), 2))
        scores = (-multiple, min(multiple, -different), different)
        verdict = ("identified", "ambiguous", "unresolved")[scores.index(max(scores))]
        test = None
        if verdict == "unresolved":
            test = next((j for j in range(table.m) if len({words[i][j] for i in ids}) > 1), None)
        return Report(verdict, ids, test)

    def __call__(self, obs: Observation) -> Report:
        if type(obs) is not Observation:
            raise ValueError("requires a noiseless observation")
        return self.read(obs.table, obs.history)
