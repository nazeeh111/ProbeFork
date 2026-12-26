"""Optional physical integration, separate from the stand-alone checks."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from probefork import Report, Table, prove, verify
from tools.codereplay.circuits import SETS, instruments

from .literal import MODES, SETTINGS, Panels, members, require
from .theory import mode, rates


def observations(h, verilog):
    devices = tuple(instruments(h))
    require(tuple(sum(1 << j for j in labels) for labels in SETS) == SETTINGS, "setting order")
    tables = [device.compile() for device in devices]
    specs = [device.as_dict() for device in devices]
    require(all(s["apparatus"] == specs[0]["apparatus"] for s in specs), "different chip")
    require(all(s["hypotheses"] == specs[0]["hypotheses"] for s in specs), "different faults")
    require(
        [j for j in range(h + 3) if any(s["probes"][j] != specs[0]["probes"][j] for s in specs)]
        == [h - 2],
        "expected one changed vector",
    )
    # Simulate every response once. The controller observes a value only on purchase.
    raw = [tuple(tuple(d.read(i, j) for j in range(h + 3)) for i in range(1 << h)) for d in devices]
    require(raw == [t.rows() for t in tables], "wire simulation and declared predictions")
    if verilog:
        from tools.verilog_replay import _simulate

        external = [tuple(map(tuple, t)) for t in _simulate(specs)]
        require(raw == external, "Verilog mismatch")
    for s, (label, u), word in Panels(h).worlds:
        i = (label << (h - 2)) + u
        require(sum(b << j for j, b in enumerate(raw[s][i])) == word, "wrong name")
    return raw, tables


def score(h, verilog):
    raw, tables = observations(h, verilog)
    n = 1 << h
    totals = Counter()
    for mask in range(1, 64):
        group = members(mask)
        mass = n * len(group)
        joint = Table(
            mass,
            tuple(
                sum(tables[s].columns[j] << (a * n) for a, s in enumerate(group))
                for j in range(h + 3)
            ),
        )
        expected, expected_classes = rates(h, mask)
        for target, name in enumerate(MODES):
            trajectory = mode(h, mask, target)
            success, cost = 0, 0
            classes = [0, 0, 0]
            for s in group:
                for truth in range(n):
                    history = ()
                    while history in trajectory:
                        j = trajectory[history]
                        history += ((j, raw[s][truth][j]),)
                    cost += len(history)
                    # The assisted reader is told s. Both unassisted readers
                    # instead receive the union over all still possible settings.
                    table = tables[s] if target == 0 else joint
                    report = prove(table, history)
                    require(verify(table, history, report, budget=h), "invalid certificate")
                    if target == 1:
                        # Permissions to name the specimen only use the whole
                        # surviving *set* of possibilities verified above.
                        names = {i % n for i in report.candidates}
                        success += int(len(names) == 1)
                        if len(names) == 1 and report.verdict == "unresolved":
                            totals["specimen_known_word_uncertain"] += 1
                    elif report.verdict != "unresolved":
                        success += 1
                        if target == 2:
                            classes[len(report.candidates) - 1] += 1
                            if report.verdict == "ambiguous":
                                guess = Report("identified", (report.candidates[0],))
                                require(not verify(joint, history, guess, budget=h), "lucky guess")
                                totals["rejected_singletons"] += 1
                    totals["trials"] += 1
                    totals[name + "_purchases"] += len(history)
            totals[name + "_successes"] += success
            require(
                (Fraction(success, mass), Fraction(cost, mass)) == expected[target],
                "outcome",
                h,
                mask,
                target,
            )
            if target == 2:
                require(tuple(Fraction(i, mass) for i in classes) == expected_classes, "classes")
    return dict(budget=h, readings=6 * n * (h + 3), **totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true")
    parser.add_argument("--verilog", action="store_true", help="also run Icarus Verilog")
    args = parser.parse_args()
    rows = [score(h, args.verilog) for h in range(3, 6)]
    if args.print:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return
    require(rows == json.loads(Path(__file__).with_suffix(".json").read_bytes()), "wire receipt")
    print(
        f"Verified {sum(t['trials'] for t in rows):,} trials and "
        f"{sum(t['readings'] for t in rows):,} responses. Icarus={args.verilog}"
    )


if __name__ == "__main__":
    main()
