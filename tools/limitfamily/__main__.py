"""Exact finite ledgers and matched path replay for the growing-width example."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

from .check import exhaustive, formula_checks, require
from .device import Design, parity

HERE = Path(__file__).resolve().parent
PRIMES = (3, 5, 7)


def examples(design, rng):
    """Force both rare corrections to be exercised, separately from random draws."""
    start = sum(design.kinds[:3])
    for _ in range(10000):
        marker = design.row(start + rng.randrange(design.kinds[3]))
        if marker:
            break
    else:
        raise ValueError("no marker found")
    for _ in range(10000):
        x = rng.getrandbits(design.d)
        edge, j = design.location(x)
        if edge:
            break
    else:
        raise ValueError("no matched address found")
    _, prefix = design.signal(0)
    v = parity(x) ^ ((x >> j) & 1) ^ parity(prefix) ^ 1
    p = prefix | v << (design.q - 1)
    extra = design.row(design.kinds[0] + x + (p << design.d))
    require(extra and extra.kind == "V", "v-correction")
    # Auxiliary word zero is a deliberate collision with the marker doubletons.
    while True:
        x = rng.getrandbits(design.d)
        if not design.location(x)[0]:
            break
    special = design.row(sum(design.kinds[:2]) + x)
    require(special and special.kind == "R" and not special.auxiliary, "marker collision")
    return marker, extra, special


def replay(design, row):
    require(row and design.row(row.proposal) == row, "unoccupied proposal")
    record = dict(proposal=row.proposal, kind=row.kind)
    for arm in ("left", "right"):
        history = design.trace(row, arm)
        n = design.terminal(arm, history)
        require(n > 0, "eliminated executed row")
        require(row.kind not in ("V", "M") or n >= 2, "correction unexpectedly isolated")
        stream = json.dumps(history, separators=(",", ":")).encode()
        record[arm] = dict(
            survivors=n,
            purchases=len(history),
            actions_and_readings=hashlib.sha256(stream).hexdigest(),
        )
    return record


def audit():
    control = [
        exhaustive(split, groups)
        for split, groups in ((2, 3), (0, 1), (0, 2), (4, 1), (6, 2), (8, 1))
    ]
    output = []
    for s in PRIMES:
        case = Design(s)
        totals = case.counts()
        rng = Random(70301 + s)
        counts = formula_checks(s)
        rows = [case.sample(rng) for _ in range(12)]
        special = [replay(case, row) for row in examples(case, rng)]
        require(special[-1]["left"]["survivors"] > 1, "marker overlay")
        result = dict(
            **counts, counts=totals, random=[replay(case, r) for r in rows], targeted=special
        )
        output.append(result)
        print("prime", s, "width", case.width, "checked", flush=True)
    return dict(control=control, families=output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prime", type=int, choices=PRIMES, help="inspect one family")
    p.add_argument("--seed", type=int, default=117)
    p.add_argument("--proposal", type=int)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--output", type=Path, help="save new audit with no replacement")
    args = p.parse_args()
    if args.prime:
        case = Design(args.prime)
        item = case.sample(Random(args.seed)) if args.proposal is None else case.row(args.proposal)
        if item is None:
            p.error("proposal is a hole in the library")
        dump = dict(replay=replay(case, item), population=case.counts())
        if args.trace:
            for arm in ("left", "right"):
                dump[arm] = case.trace(item, arm)
        print(json.dumps(dump, sort_keys=True, indent=2))
    else:
        result = json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x") as f:
                f.write(result)
        else:
            require(result == (HERE / "checked.json").read_text(), "different ledger")
            print("Matched checked.json")


if __name__ == "__main__":
    main()
