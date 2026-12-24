"""Two single-panel controls for prioritized diagnosis, exchanging one pair of names.

Only the two rows in a single old doubleton exchange their last response.
This intentionally fails the ordinary matched-generator nontriviality test.
The physical devices are checked separately from the class-weighted planners.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from probefork import Panel, Table, Oracle, Retention, check_retention, coverage, indices
from probefork.realize import aperture, circuit, grating
from tools import optical_replay, verilog_replay
from tools.check_rows import winning_sets

SOURCE = Path(__file__).resolve().parents[1]
JOINED = Table(9, (332, 432, 192, 256, 42, 41, 67))


def require(value, why):
    if not value:
        raise ValueError(why)


def devices(maker):
    common, probes = maker(JOINED)
    panels = []
    for j in (-3, -2):
        panel = Panel.from_dict(dict(**common, probes=[*probes[:-3], probes[j]], invert=[0] * 5))
        require(
            panel.compile() == Table(JOINED.n, (*JOINED.columns[:-3], JOINED.columns[j])),
            "device changed",
        )
        panels.append(panel)
    return panels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verilog", action="store_true")
    p.add_argument("--write-examples", action="store_true")
    opts = p.parse_args()
    sites = {}
    for tag, maker in (("optics", aperture), ("circuit", circuit), ("grating", grating)):
        items = devices(maker)
        for arm, panel in zip(("a", "b"), items, strict=True):
            data = panel.as_dict()
            if tag != "grating":
                f = SOURCE / "examples" / tag / f"priority-{arm}.json"
                if opts.write_examples and not f.exists():
                    with f.open("x", encoding="utf-8") as stream:
                        json.dump(data, stream, sort_keys=True, indent=2)
                        stream.write("\n")
                require(
                    Panel.from_dict(json.loads(f.read_text())).as_dict() == data, "example differs"
                )
            if tag == "circuit" and not opts.verilog:
                continue
            replay = verilog_replay.replay if tag == "circuit" else optical_replay.replay
            require(
                replay(data) == [list(x) for x in panel.compile().rows()], "ground truth mismatch"
            )
        sites[tag] = [p.as_dict()["probes"][-1] for p in items]
    a, b = (p.compile() for p in devices(aperture))
    leaves = []
    for j in range(6):
        for tests in combinations(range(5), j):
            winners = []
            distributions = []
            for t in (a, b):
                words = [tuple(r[k] for k in tests) for r in t.rows()]
                law = Counter(words)
                distributions.append(law)
                winners.append([i for i, w in enumerate(words) if law[w] == 1])
            require(
                distributions[0] == distributions[1] and winners[0] == winners[1], "batch mismatch"
            )
            leaves.append(dict(tests=tests, certified=winners[0]))
    sides = []
    for t in (a, b):
        oracle = Oracle(t)
        wins = winning_sets(t, 3)
        entries = {}
        for first in ("keep", "total"):
            planner = Retention(t, [0], first=first)
            proof = planner.proof(3)
            require(check_retention(t, 3, [0], proof, first=first), "priority proof")
            solved, kept = proof["solved"], proof["kept"]
            points = [(s.bit_count(), s & 1) for s in wins]
            best = max(points, key=lambda x: x if first == "total" else x[::-1])
            require((solved, kept) == best, "dominated")
            entries[first] = dict(solved=solved, kept=kept)
        v = oracle.value(3).solved
        sides.append(
            dict(
                columns=t.columns,
                forced=[x.solved for x in oracle.q(3)],
                optima=[indices(s) for s in wins if s.bit_count() == v],
                cases=coverage(t, 3)["rows"],
                **entries,
            )
        )
    require(sides[0]["keep"]["solved"] == 5 and sides[1]["keep"]["solved"] == 6, "wrong witness")
    require(sides[0]["total"]["kept"] == 0 and sides[1]["total"]["kept"] == 1, "wrong priorities")
    print(
        json.dumps(dict(verilog=opts.verilog, changes=sites, subsets=leaves, sides=sides), indent=2)
    )


if __name__ == "__main__":
    main()
