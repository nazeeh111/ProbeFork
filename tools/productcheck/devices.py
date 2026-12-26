"""A minimal three-setting conflict on an executable circuit or grating."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from probefork import (
    BatchDecoder,
    BatchMargins,
    Episode,
    Oracle,
    Panel,
    Report,
    Table,
    prove,
    verify,
)
from probefork.quartet import _grating
from probefork.realize import circuit

from .conflict import common, instrument
from .named import labels, named_batch, require
from .product import columns, grids, positions, powerset

BUDGET = 3
MARKERS = (1, 2, 3)
SLOT = 4


def supports():
    """Keep two even neighbors of each of the four active odd tags."""
    b, tags = labels(BUDGET, 4, separated=True)
    require(b == 6 and tags == ((21,), (26,), (38,), (41,)), "odd tags")
    guards = {x ^ (1 << i) for (x,) in tags for i in list(positions(x))[:2]}
    _, _, build = instrument(BUDGET, 1, 4, simple=True)
    result = []
    for i in MARKERS:
        words = build(1 | (1 << i))
        rows = [v for v in words if (v >> 6) in guards or v & 15 or (v >> 6).bit_count() % 2]
        require(len(rows) == 64, "sparse support")
        result.append(tuple(rows))
    return tuple(result)


def devices(device):
    """The instrument changes only the first context test, at index four."""
    require(device in ("circuit", "grating"), "device")
    cols = [columns(12, row) for row in supports()]
    alternatives = [g[SLOT] for g in cols]
    base = cols[0][:SLOT] + cols[0][SLOT + 1 :]
    combined = Table(64, (*base, *alternatives, alternatives[-1], 0))
    create = circuit if device == "circuit" else _grating
    spec, probes = create(combined)
    held = probes[:-5]
    family = []

    for probe in probes[-5:-2]:
        visible = [*held[:SLOT], probe, *held[SLOT:]]
        family.append(Panel.from_dict({**spec, "probes": visible, "invert": [0] * 12}))
    require(len(set(family)) == 3, "settings")
    return tuple(family)


def choice(table):
    """Ask one local binary question before any purchases."""
    return table.survivors(((1, 1), (4, 0), (5, 0))).bit_count() == 2


def opening(parity, yes):
    return 0 if parity else (2 if yes else 1)


def selection(table, name, yes):
    x, y = table.read(name, 4), table.read(name, 5)
    action = opening(x ^ y, yes)
    history = ((4, x), (5, y), (action, table.read(name, action)))
    reply = prove(table, history)
    require(verify(table, history, reply, budget=3), "replay")
    require(name in reply.candidates, "missing true name")
    if reply.verdict == "unresolved":
        require(
            not verify(table, history, Report("identified", (name,)), budget=3),
            "lucky guess accepted",
        )
        require(
            not verify(table, history, Report("ambiguous", reply.candidates), budget=3),
            "separable set accepted as ambiguity",
        )
    return int(reply.verdict == "identified"), history, reply


def validate(panel, words, known, arm):
    target = Table(64, columns(12, words))
    table = panel.compile()
    require(table == target and table.rows() == tuple(map(tuple, known)), "device rows")
    margins, bits = BatchMargins.collect(table, 3, resolution=1)
    greedy = BatchDecoder(margins).policy(bits)
    require(tuple(greedy.q().values()) == Oracle(table).q(3), "policy equivalence")
    yes = choice(table)
    require(yes == (arm == 1), "binary question")
    records = [selection(table, name, yes) for name in range(table.n)]
    wins = [name for name, (score, _, _) in enumerate(records) if score]
    require(len(wins) == 4, "capability")
    raw = sum(selection(table, name, False)[0] for name in range(table.n))
    require(raw == (2 if arm == 1 else 4), "raw")

    for name in (wins[0], next(j for j in range(table.n) if j not in wins)):
        run = Episode(panel, name, BUDGET)
        x = run.measure(4).history[-1][1]
        y = run.measure(5).history[-1][1]
        history = run.measure(opening(x ^ y, yes)).history
        score, expected, reply = records[name]
        require(history == expected, "sensor disagreement")
        issued = run.submit(reply)
        require(issued.valid and issued.reward == score and issued.spent == 3, "reward")
    return {"setting": arm, "yes": yes, "identified": wins, "raw": raw}


def audit():
    from tools.optical_replay import replay
    from tools.verilog_replay import _simulate

    rows = supports()
    original = None
    tables = []
    for words in rows:
        require(named_batch(12, rows[0], words, 4) is None, "fixed winner")
        counts, detail, winners, _, q = grids(words, 12, 3, 1)
        report = counts, {j: sorted(c) for j, c in detail.items()}, winners, q
        if original is None:
            original = report
        require(original == report, "public equality or forced values")
        tables.append(columns(12, words))
    for subset in powerset(range(3), 3):
        if subset:
            estimate = common([tables[i] for i in subset], 64, 3)
            require(estimate == (min(10, len(subset) * 4), -192 * len(subset)), "common")
    recordings = {}
    for device in ("circuit", "grating"):
        data = devices(device)
        source = [panel.as_dict() for panel in data]
        out = _simulate(source) if device == "circuit" else [replay(p) for p in source]
        recordings[device] = [
            validate(panel, w, y, i)
            for panel, w, y, i in zip(data, rows, out, MARKERS, strict=True)
        ]
    require(recordings["grating"] == recordings["circuit"], "device transfer")
    return {"per_device": 3 * 64 * 12, "episodes": 12, "results": recordings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("circuit", "grating"), default="circuit")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--setting", type=int, choices=MARKERS, help="emit one panel as JSON")
    mode.add_argument("--check", action="store_true", help="replay both devices and check records")
    mode.add_argument("--print", dest="emit", action="store_true", help="print fresh records")
    args = parser.parse_args()
    if args.setting:
        panel = devices(args.device)[args.setting - 1]
        print(json.dumps(panel.as_dict(), separators=(",", ":")))
        return
    fresh = json.dumps(audit(), indent=2, sort_keys=True) + "\n"
    if args.emit:
        print(fresh, end="")
        return
    require(
        fresh == Path(__file__).with_suffix(".json").read_text(encoding="utf-8"),
        "different replay record",
    )
    print("Verified 2,304 Verilog outputs, 2,304 optical readings and twelve live episodes.")


if __name__ == "__main__":
    main()
