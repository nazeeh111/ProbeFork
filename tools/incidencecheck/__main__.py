"""Run the incidence audit. Add --refit for complete optimization replay."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

from . import require
from .core import cpu
from .deployment import replay
from .diagnostics import faults
from .fit import MODES, RESULTS, SEEDS, inputs, verify_one
from .reports import verify


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ledgers(folder, seeds):
    records = []
    for seed in seeds:
        for mode in MODES:
            path = folder / "weights" / f"{mode}-{seed}.jsonl"
            log = [json.loads(z) for z in path.read_bytes().splitlines()]
            records.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "updates": len(log) - 1,
                    "purchases": sum(r["measured"] for r in log[1:]),
                    "trace": log[-1]["trace"],
                    "exposure": log[-1]["exposure"],
                }
            )
    return records


def audit(folder, *, refit=False, regenerate=False, smoke=False):
    cpu()
    seeds = (408,) if smoke else SEEDS
    pairs = inputs()
    records = ledgers(folder, seeds)
    if refit:
        for row in records:
            computed = verify_one(folder, pairs, row["mode"], row["seed"])
            require(computed == row, "optimizer receipt")
    panels, details = replay(folder, smoke=smoke, regenerate=regenerate)
    files = details.pop("files")
    updates = sum(r["updates"] for r in records)
    details["training"] = {
        "fits": len(records),
        "updates": updates,
        "episodes": 96 * updates,
        "purchases": sum(r["purchases"] for r in records),
        "files_sha256": fingerprint(files),
        "ledger_sha256": fingerprint(records),
    }
    details["reports"] = verify(folder, panels, smoke=smoke)
    details["rejected_changes"] = faults(folder, smoke=smoke)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=RESULTS)
    parser.add_argument("--regenerate", action="store_true", help="redraw each evaluation system")
    parser.add_argument("--refit", action="store_true", help="repeat every Adam update")
    parser.add_argument(
        "--smoke", action="store_true", help="use an existing seed-408 pilot folder"
    )
    parser.add_argument("--emit", action="store_true", help="print without comparing evidence.json")
    args = parser.parse_args()
    result = audit(args.folder, refit=args.refit, regenerate=args.regenerate, smoke=args.smoke)
    if not (args.smoke or args.emit):
        expected = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
        require(result == expected, "incidence evidence changed")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
