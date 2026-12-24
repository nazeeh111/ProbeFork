"""Re-execute, verify and unpack the fixed transfer cohorts. No learned policy is loaded."""

import argparse
from pathlib import Path

import numpy as np

from .. import catalog
from .rules import ARMS, COHORTS, PRIORITY, RESULTS, design, digest, require


def exclusions():
    old = sorted((RESULTS / "datasets").glob("*.jsonl.gz"))
    previous = sorted((RESULTS / "handoff/data").glob("*.jsonl.gz"))
    require(len(old) == 16 and len(previous) == 3, "incomplete exclusions")
    return old + previous


def panels(folder):
    design()
    prior = exclusions()
    rng = np.random.default_rng(PRIORITY)
    for cohort, spec in COHORTS.items():
        file = folder / "data" / f"{cohort}.jsonl.gz"
        require(file.is_file(), "missing evaluation data " + cohort)
        catalog.create(file.parent, cohort, spec, prior)
        prior.append(file)
        records = list(catalog.records(file))
        for row in records:
            catalog.verify_record(row)
        columns = np.array([[r["columns"][a] for a in ARMS] for r in records], np.uint32)
        ids = np.array([r["id"] for r in records])
        perm = np.array([rng.permutation(7) for _ in records], np.int8)
        require(columns.shape == (spec["count"], 2, 7), "cohort shape")
        slots = np.array([r["family"]["slot"] for r in records], np.int8)
        require(
            np.array_equal(
                columns[:, 0] != columns[:, 1],
                np.arange(7)[None] == slots[:, None],
            ),
            "not one changed measurement",
        )
        print(cohort, len(ids), "system predictions verified", digest(file), flush=True)
        yield cohort, dict(
            ids=ids,
            original=columns,
            perm=perm,
            slot=slots,
            columns=np.take_along_axis(columns, perm[:, None, :], axis=2),
        )


def generate(folder):
    design()
    prior = exclusions()
    for cohort, spec in COHORTS.items():
        catalog.create(folder / "data", cohort, spec, prior)
        prior.append(folder / "data" / f"{cohort}.jsonl.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if args.generate:
        generate(args.folder)
    for _ in panels(args.folder):
        pass
