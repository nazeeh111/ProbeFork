"""Two finite boundary cases with executable physical realizations.

This module uses the standard library. The default checks both simulators
and every true candidate at one prescribed optimal prefix.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from probefork import Episode, Oracle, Panel, Selector, Table, prove
from probefork.realize import aperture, circuit

from .control import priority
from .model import ensure

EVIDENCE = Path(__file__).resolve().parent / "evidence"


def challenge():
    """A controlled handoff at a count-optimal two-purchase prefix."""
    return Table(16, (61440, 53184, 68, 40462, 29104, 53172, 48760))


def padding():
    """Two optional parity readings, known after observing columns 3, 4, 5."""
    words = [0, 1, 2, 3, 4]
    words.extend((p << 3) + p for p in range(1, 8))
    words.extend((p << 3) + (7 - p) for p in range(1, 5))
    cols = [sum(((x >> i) & 1) << j for j, x in enumerate(words)) for i in range(6)]
    return Table(16, (*cols, cols[3] ^ cols[4], cols[4] ^ cols[5]))


def physical(table, device):
    ensure(table.n == 16 and table.m in (7, 8), "unexpected example dimensions")
    if device == "circuit":
        description, probes = circuit(table)
    elif device == "optics":
        # Four-bit row labels distinguish the *physical* masks in the offline
        # codebook. Only the first m readings are available to the agent.
        tags = [0xAAAA, 0xCCCC, 0xF0F0, 0xFF00]
        if table.m == 8:
            # The wider example already has distinct words. Only three
            # coordinates of the codebook are left unused.
            tags = [0, 0, 0]
        enlarged = Table(16, (*table.columns, *tags))
        description, probes = aperture(enlarged)
        probes = probes[: table.m]
    else:
        raise ValueError("unknown device")
    candidates = description["hypotheses"]
    ensure(
        len({json.dumps(y, sort_keys=True) for y in candidates}) == len(candidates),
        "physical library contains duplicates",
    )
    panel = Panel.from_dict(dict(**description, probes=probes, invert=[0] * table.m))
    ensure(panel.compile() == table, "wrong physical realization")
    return panel


def gain(table, live, j):
    side = live & table.columns[j]
    return sum(t.bit_count() for t in (side, live ^ side) if t in table.blocks)


def final_score(table, live, j):
    left = live & table.columns[j]
    right = live ^ left
    return priority(
        table.n,
        min(left.bit_count(), right.bit_count()),
        sum(bool(left & b) for b in table.blocks),
        sum(bool(right & b) for b in table.blocks),
    )


def branches(table):
    return tuple(
        (table.columns[0] if a else table.full ^ table.columns[0])
        & (table.columns[1] if b else table.full ^ table.columns[1])
        for a in (0, 1)
        for b in (0, 1)
    )


def walk(panel, trained):
    actor = Selector(panel.compile())
    outcomes = Counter()
    for i in range(16):
        run = Episode(panel, i, 3)
        run.measure(0)
        obs = run.measure(1)
        if trained:
            j = actor.choose(obs.live, 1)
        else:
            j = max(
                obs.table.splitters(obs.live), key=lambda q: final_score(obs.table, obs.live, q)
            )
        result = run.measure(j)
        report = prove(result.table, result.history)
        score = run.submit(report)
        ensure(score.valid and score.spent == 3, "invalid diagnosis or timing")
        outcomes[report.verdict] += 1
    return dict(outcomes)


def examples(folder=None, *, verilog=False, source=EVIDENCE):
    from tools import optical_replay, verilog_replay

    report = {}
    for label, table in (("handoff", challenge()), ("padding", padding())):
        cuts = {min(c, table.full ^ c) for c in table.columns}
        ensure(0 not in cuts and len(cuts) == table.m, "duplicate or constant global tests")
        opt = Oracle(table)
        item = {"columns": table.columns, "classes": len(table.blocks)}
        report[label] = item
        if label == "handoff":
            item.update(
                adaptive=opt.value(3).solved,
                fixed=opt.fixed(3)[0],
                roots=[x.solved for x in opt.q(3)],
            )
            item["branches"] = [
                {
                    "mask": s,
                    "rows": s.bit_count(),
                    "gains": [
                        gain(table, s, j) if j in table.splitters(s) else None for j in range(2, 7)
                    ],
                }
                for s in branches(table)
            ]
            best = sum(max(gain(table, s, j) for j in table.splitters(s)) for s in branches(table))
            ensure(item["fixed"] == 7 and item["adaptive"] == best == 9, "unexpected optimum")
        else:
            live = table.survivors(((3, 0), (4, 0), (5, 0)))
            ensure(
                live == 31 and len(Table(16, table.columns[:6]).blocks) == 16,
                "padding changed surviving set or resolution",
            )
            ensure(set(table.splitters(live)) == {0, 1, 2}, "padding changed cuts")
        for device in ("circuit", "optics"):
            panel = physical(table, device)
            if device == "optics" or verilog:
                tester = optical_replay if device == "optics" else verilog_replay
                ensure(
                    tester.replay(panel.as_dict()) == [list(row) for row in table.rows()],
                    "separate physical simulator disagreed",
                )
            if label == "handoff":
                control, learned = walk(panel, False), walk(panel, True)
                ensure(
                    control["unresolved"] == 7 and learned["unresolved"] == 9,
                    "portable policy changed",
                )
                item[device] = {"analytic": control, "paired_seed101": learned}
            if folder:
                path = folder / f"{label}-{device}.json"
                with path.open("x", encoding="utf8") as out:
                    out.write(json.dumps(panel.as_dict(), separators=(",", ":")) + "\n")
            else:
                path = source / f"{label}-{device}.json"
                ensure(json.loads(path.read_text()) == panel.as_dict(), "saved apparatus differs")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--verilog", action="store_true")
    args = parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
    print(json.dumps(examples(args.write, verilog=args.verilog), indent=2))


if __name__ == "__main__":
    main()
