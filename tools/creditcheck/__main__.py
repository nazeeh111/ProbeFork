"""Recompute the terminal-evidence audit, reading only the supplied study records."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from . import baseline, minimum, paired, population, profiled, utility
from .common import (
    COHORTS,
    HERE,
    PINS,
    ROOT,
    SEEDS,
    SOURCE,
    TRAINER,
    VARIANTS,
    digest,
    get_pins,
    require,
)

STAGES = ("proof", "panels", "training", "reports")


def training_summary(runs, folder=SOURCE):
    from .updates import evidence_control, exposure

    require(
        [(r["seed"], r["mode"]) for r in runs] == [(s, v) for s in SEEDS for v in VARIANTS],
        "training roster",
    )
    require(len({r["draws"] for r in runs}) == len(SEEDS), "wrong exposure grouping")
    for s in SEEDS:
        require(
            len({r["draws"] for r in runs if r["seed"] == s}) == 1, "different noise per treatment"
        )
    return dict(
        exposure=exposure(folder, runs),
        evidence_only=evidence_control(folder),
        clipped_steps=sum(x["clip_count"] for x in runs),
        available=sum(x["available"] for x in runs),
        valid=sum(x["valid"] for x in runs),
        certified=sum(x["certified"] for x in runs),
        runs=runs,
        trials=sum(x["trials"] for x in runs),
        steps=sum(x["steps"] for x in runs),
        snapshots=sum(x["logged"] for x in runs),
        peak=max(x["peak"] for x in runs),
        controls=sum(x["signed_control"] for x in runs),
        tolerance=1e-8,
    )


def stage(key, folder):
    if key == "proof":
        return dict(
            weights=utility.run(folder),
            matched=paired.run(),
            minimum=minimum.run(),
            baseline=baseline.run(),
            profiled=profiled.run(),
        )
    if key == "panels":
        return population.run(folder)
    if key == "training":
        from .updates import run

        return training_summary(run(folder), folder)
    if key == "reports":
        from .contrasts import verify

        return verify(folder)
    raise ValueError("unknown stage")


def matches(a, b, key=None):
    # Canonical stored counts, schedules, choices and witness identities.
    # Machine roundoff in a reimplementation can differ while remaining
    # within the announced error bounds.
    if type(b) is dict:
        return type(a) is dict and a.keys() == b.keys() and all(matches(a[k], b[k], k) for k in b)
    if type(b) is list:
        return type(a) is list and len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    if type(b) is float:
        if type(a) is not float or not math.isfinite(a):
            return False
        if key == "peak":
            return 0 <= a < 1e-8 and 0 <= b < 1e-8
        return math.isclose(a, b, rel_tol=0.0, abs_tol=2e-13)
    return a == b


def inputs():
    get_pins()
    trigger = ROOT / "experiments/incentives/train.py"
    require(digest(trigger) == TRAINER, "changed trainer")
    return dict(pins=PINS, trainer=TRAINER, seeds=list(SEEDS), held_out=list(COHORTS))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stages",
        nargs="*",
        metavar="STAGE",
        help="proof, panels, training, reports. Defaults to all stages.",
    )
    p.add_argument("--folder", type=Path, default=SOURCE)
    p.add_argument("--write", type=Path, help="write a fresh diagnostic receipt to a new file")
    args = p.parse_args()
    requested = args.stages or STAGES
    if not set(requested) <= set(STAGES):
        p.error("unknown stage")
    output = dict(inputs=inputs())
    if args.write is not None:
        if args.write.exists():
            p.error("output already exists")
    else:
        reference = json.loads((HERE / "receipt.json").read_text())
        require(output["inputs"] == reference["inputs"], "different inputs")
    for key in requested:
        got = stage(key, args.folder)
        # Normalize any tuples in the new computation.
        output[key] = json.loads(json.dumps(got, allow_nan=False))
        if args.write is None:
            require(matches(output[key], reference[key]), f"receipt mismatch in {key}")
        print("Passed", key, flush=True)
    if args.write is not None:
        with args.write.open("x") as stream:
            json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
