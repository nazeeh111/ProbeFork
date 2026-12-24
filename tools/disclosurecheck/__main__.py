"""Verify the four disclosure policies from original mechanisms and paths."""

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from . import PLAN, ROOT, require
from .controls import faults, small
from .intervals import INDEX_PIN
from .menus import design, digest, orbit_sizes, read
from .replay import audit
from .report import Totals, check_display
from .tree import optimize

RECEIPT = Path(__file__).with_name("evidence.json")


def unpack(pairs):
    parsed = dict(pairs)
    require(len(parsed) == len(pairs), "duplicate key")
    return parsed


def archive(folder, cohort):
    file = folder / "paths" / f"{cohort.key}.jsonl.gz"
    header = {"source": digest(cohort.path), "protocol": PLAN, "cohort": cohort.key}
    results = {h: Totals(cohort, h) for h in cohort.budgets}
    ledger = Counter()
    with gzip.open(file, "rt", encoding="utf8") as stream:
        require(json.loads(next(stream), object_pairs_hook=unpack) == header, "archive header")
        tests = []
        for i, menu in enumerate(read(cohort)):
            largest = menu.validate()
            answers = optimize(menu.arms, cohort.budgets, menu.openings)
            inputs = []
            for h, totals in results.items():
                row = json.loads(next(stream), object_pairs_hook=unpack)
                inputs.append(row)
                checked = audit(menu, h, row, answers[h], largest)
                totals.add(menu, checked)
            if i == 0 and cohort.key == "optics":
                tests = faults(menu, inputs)
            if cohort.spec:
                ledger["physical_readings"] += 2 * menu.n * menu.m
        require(next(stream, None) is None, "extra path data", cohort.key)
    summaries = []
    for totals in results.values():
        summaries.append(totals.result())
        ledger.update(totals.ledger)
    if not cohort.spec:
        ledger["signed_orbits"] = orbit_sizes(cohort)
    ledger.update(systems=cohort.count, pairs=len(results) * cohort.count)
    return digest(file), summaries, ledger, tests, results[3].timing()


def verify(folder, only=None):
    receipt = {"protocol": PLAN, "unpruned": small(), "checks": {}}
    summary = {"protocol": PLAN, "paths": {}, "populations": []}
    totals = Counter()
    for cohort in design():
        if only and only != cohort.key:
            continue
        print(f"Replaying {cohort.key}", file=sys.stderr, flush=True)
        pin, values, counts, controls, timing = archive(folder, cohort)
        receipt["checks"][cohort.key] = dict(counts)
        totals.update(counts)
        if timing:
            receipt.setdefault("timing", {})[cohort.key] = timing
        if controls:
            receipt.update(rejected=controls, resampling_indices=INDEX_PIN)
        summary["paths"][cohort.key] = pin
        summary["populations"].extend(values)
    if only:
        require(summary["paths"], "unknown cohort")
        return {"audit": receipt, "report": summary}
    metrics = folder / "summary.json"
    table = folder / "summary.tsv"
    recorded = json.loads(metrics.read_bytes(), object_pairs_hook=unpack)
    require(
        json.dumps(recorded, sort_keys=True) == json.dumps(summary, sort_keys=True),
        "summary disagrees with exact replay",
    )
    check_display(table, summary["populations"])
    return dict(**receipt, totals=dict(totals), summary=digest(metrics), table=digest(table))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results/disclosure")
    parser.add_argument(
        "--only",
        choices=[c.key for c in design()],
        help="emit one cohort's replay, skipping aggregate comparisons",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        help="emit the fresh receipt, skipping the stored receipt comparison",
    )
    args = parser.parse_args()
    result = verify(args.folder, args.only)
    output = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.print or args.only:
        print(output, end="")
    else:
        require(output.encode() == RECEIPT.read_bytes(), "receipt mismatch")
        print("Verified", result["totals"])


if __name__ == "__main__":
    main()
