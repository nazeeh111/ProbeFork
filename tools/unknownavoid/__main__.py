"""Regenerate the post hoc test-removal study without retraining."""

import argparse
from pathlib import Path
import numpy as np

from tools.unknownreplay import COHORTS, digest, encode, require
from tools.unknownreplay.statistics import Resamples

from .effects import describe
from .replay import SOURCE, analyze, load


def compare(path, actual):
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted(actual), "array names")
        for name, data in actual.items():
            stored = archive[name]
            require(
                stored.dtype == data.dtype and np.array_equal(stored, data),
                "record mismatch",
                path.name,
                name,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="write to a fresh output directory")
    args = parser.parse_args()
    destination = args.save or Path(__file__).parent / "records"
    if args.save:
        destination.mkdir(parents=True, exist_ok=False)
    bank = load()
    rng = Resamples(False)
    summary = {
        "source": digest(SOURCE / "evaluation.json"),
        "post_hoc": True,
        "resamples": rng.size,
        "rng": 250152,
        "cohorts": {},
    }
    for key in COHORTS:
        print(key, flush=True)
        arrays = analyze(key, bank)
        path = destination / (key + ".npz")
        if args.save:
            with path.open("xb") as out:
                np.savez_compressed(out, **arrays)
        compare(path, arrays)
        summary["cohorts"][key] = describe(key, arrays, rng)
        del arrays
    results = destination / "summary.json"
    payload = encode(summary)
    if args.save:
        with results.open("xb") as out:
            out.write(payload)
    require(results.read_bytes() == payload, "different summary")
    print("Verified all systems, worlds, priorities and intervals.")


if __name__ == "__main__":
    main()
