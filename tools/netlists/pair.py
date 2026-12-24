"""Install either detector on the same ordinary measurements and candidate library."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json

from probefork import Table, Oracle, indices

from .controller import LastCheck
from .devices import PEER, require
from .readout import PAIRS
from .systems import RESULTS, ROLES, cases


@dataclass(frozen=True)
class DetectorPair:
    """A public 17-row model and two expanded, executable response tables.

    The last row is the rival. The remaining rows of each expanded table
    are distinct external response functions on the full input cube.
    """

    identifier: str
    declared: Table
    single: Table
    nonlinear: Table
    selected: tuple[int, ...]
    names: tuple[tuple[str, ...], ...]
    tests: tuple[str, ...]
    sensors: tuple[str, str]

    @classmethod
    def archived(cls, identifier="add8u_0FP-pins-002", *, role=None, folder=RESULTS):
        item = next((r for r in cases(folder) if r["id"] == identifier), None)
        require(item is not None and item.get("capability"), "unknown case or unavailable detector")
        options = ROLES[item["regime"]]
        role = options[0] if role is None else role
        require(role in options, "invalid scored arm")
        key = identifier + "/" + role
        name = item["design"]
        meta = json.loads((folder / f"{name}.json").read_text())

        def find(file, identity):
            with gzip.open(folder / f"{file}.jsonl.gz", "rt") as f:
                return next(r for r in map(json.loads, f) if r["id"] == identity)

        words = find("expanded", key)["words"]
        alarms = find("alarms", identifier)["alarms"]
        cap = item["capability"]
        peer = item["peer"][role]
        known = LastCheck(Table(16, item["columns"][role]), peer, cap["bit"]).augmented
        n = len(words)
        labels = []
        for group in meta["classes"]:
            labels.append(
                tuple(
                    "healthy" if f["signal"] == "healthy" else f"{f['signal']} stuck {f['stuck']}"
                    for f in group["aliases"]
                )
            )
        labels.append(("healthy " + PEER[name],))
        selected = tuple(item["groups"])
        common = tuple(
            sum(((w >> j) & 1) << i for i, w in enumerate(words)) | (peer[j] << n) for j in range(7)
        )

        def expanded(bad):
            detector = (1 << n) | sum(1 << i for i in bad)
            if cap["bit"]:
                detector ^= (1 << (n + 1)) - 1
            t = Table(n + 1, (*common, detector))
            for i, g in enumerate((*selected, n)):
                require(
                    all(known.read(i, j) == t.read(g, j) for j in range(t.m)),
                    "declared instrument readings differ",
                )
            return t

        def xy(v):
            return f"A={v % 256} B={v // 256}"

        tests = tuple(
            f"{xy(v)}  parity on output mask {mask:#x}  XOR {inv}"
            for mask, v, inv in item["measurements"][role]
        )
        v, _, target = PAIRS[name]
        sensors = (
            f"{xy(cap['sentinel'])}  pin {cap['pin']}",
            f"{xy(v)}  low two bits equal {target}  XOR {cap['bit']}",
        )
        return cls(
            key, known, expanded(alarms), expanded(()), selected, tuple(labels), tests, sensors
        )

    def planner(self, *, nonlinear=False):
        table = self.nonlinear if nonlinear else self.single
        rival = 1 << (table.n - 1)
        return Oracle(table, (rival - 1, rival))

    def collisions(self):
        """Nominal full-function IDs that imitate the rival on all eight tests."""
        t = self.single
        marker = 1 << (t.n - 1)
        block = next(g for g in t.blocks if g & marker)
        return indices(block ^ marker)
