"""Re-execute physical panels, check the ledger and verify independent signatures."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import DEFAULT, counter, digest, earlier, register, report, rows, source, specifications
from .forest import require
from .physical import icarus, validate


def measurements(data, spec, verilog=False):
    panels, words = [], []
    for row in data:
        panel, raw = validate(row, spec)
        panels.append(panel)
        words.append(raw)
    n = len(data)
    report = dict(
        systems=n,
        distinct=n * 16 * 10,
        archived=n * 16 * (6 + 4 * 7),
        placement_slots=counter(r["placement"]["slot"] for r in data),
        measured_digest=digest(words),
    )
    if spec["domain"] == "circuit" and verilog:
        require(icarus(panels, words) == report["distinct"], "Icarus reading count")
    return report


def verify(root, verilog):
    specs = specifications()
    source(root)
    devices, cuts = earlier(root)
    result = dict(prior_devices=len(devices), prior_signatures=len(cuts), cohorts={})
    for name, spec in specs.items():
        data, _, details = rows(root, name)
        for row in data:
            require(register(row, devices, cuts), "previously seen instrument", row["id"])
        result["cohorts"][name] = dict(**details, **measurements(data, spec, verilog))
    result.update(total_devices=len(devices), total_signatures=len(cuts))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument(
        "--verilog", action="store_true", help="also check independent HDL simulation"
    )
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    obj = verify(args.root, args.verilog)
    report(obj, "devices.json", args.print)
    if not args.print:
        counts = obj["cohorts"].values()
        print(f"Matched {sum(c['archived'] for c in counts):,} archived measurement positions.")
        if args.verilog:
            print("The separate Icarus simulation also reproduced all circuit readings.")


if __name__ == "__main__":
    main()
