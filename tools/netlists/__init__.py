"""Executable fault diagnosis on five open-source combinational designs.

From a source checkout, the standard library suffices for both loading a
frozen case and sampling a new one. Only pass observations to a policy.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from random import Random

from probefork import Family, Panel

from .controller import LastCheck
from .devices import DESIGNS, device
from .library import Fault, build
from .systems import RESULTS, panel, sample_case
from .pair import DetectorPair

__all__ = ["Bench", "Case", "DESIGNS", "LastCheck", "DetectorPair"]


@dataclass(frozen=True)
class Case:
    """Experimenter's view of a library. No hidden row has been sampled."""

    design: str
    seed: int
    fixture: Panel | Family
    hypotheses: tuple[Fault, ...]
    identifier: str | None = None

    @property
    def healthy(self) -> int:
        return next(i for i, f in enumerate(self.hypotheses) if f.signal == "healthy")


class Bench:
    """One physical design with either archived or procedurally sampled faults.

    Use a single bench for repeated draws. It lazily stores complete response
    functions, which take tens of megabytes for the multipliers.
    """

    def __init__(self, design: str):
        if design not in DESIGNS:
            raise ValueError(f"expected one of {', '.join(DESIGNS)}")
        self.design = design
        self._chip = device(design)
        self._library = None

    def _case(self, row):
        return Case(
            self.design,
            row["seed"],
            panel(row, self._chip),
            tuple(Fault(**x) for x in row["faults"]),
            row.get("id"),
        )

    def archived(self, index: int, *, matched: bool = False, folder=RESULTS) -> Case:
        """Return the zero-based case from the single-pin or parity stratum."""
        if type(index) is not int or index < 0 or type(matched) is not bool:
            raise ValueError("expected a nonnegative case number and Boolean matched flag")
        identifier = f"{self.design}-{'parity' if matched else 'pins'}-{index:03d}"
        with gzip.open(folder / f"{self.design}.jsonl.gz", "rt") as f:
            for row in map(json.loads, f):
                if row["id"] == identifier:
                    return self._case(row)
        raise IndexError(identifier)

    def draw(self, seed: int, *, matched: bool = False, attempts: int = 512) -> Case:
        """Draw a library. No train/test or prior system exclusions are applied."""
        if (
            type(seed) is not int
            or type(attempts) is not int
            or attempts < 1
            or type(matched) is not bool
        ):
            raise ValueError("expected integer seed, positive attempts and Boolean matched")
        if self._library is None:
            self._library = build(self.design)
        rng = Random(seed)
        for _ in range(attempts):
            candidate = sample_case(self._library, "parity" if matched else "pins", rng)
            if candidate:
                return self._case(dict(seed=seed, **candidate))
        raise LookupError("no eligible menu in the specified draws")
