"""Reconstruct all fitting evidence for the five fixed-certificate learners."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import FOLDER, MODES, PLAN, PROJECTION, SEEDS, VIEWS, require
from .backprop import verify_first
from .optimizer import arrays, build, compare, cpu, create, manifest, replay
from .population import training
from .records import SCRIPTS, decode, encode, inventory, same, training_record, verify_inputs
from .streams import pins, schedule


def fingerprint(content):
    return sha256(encode(content).encode("utf8")).hexdigest()


def verify(folder, *, cache=None, pilot=False, quick=False):
    """Check the released evidence without importing the study or the simulator."""
    cpu()
    seeds = (233,) if pilot else SEEDS
    steps = 8 if pilot else 512
    inventory(folder, seeds, steps)
    weights, words = training()
    population, banks = build(weights, words)
    sample_tallies = {
        k: {"purchases": 0, "wins": 0, "stops": [0]*3} for k in MODES if k not in VIEWS
    }
    ledger = {}
    visits = np.zeros((len(weights), 16), dtype=np.int64)
    clipping = {method: [] for method in MODES}
    for seed in seeds:
        stream = schedule(seed, weights, steps)
        initialization = arrays(create(seed))
        verify_inputs(folder, seed, initialization, stream)
        selected = np.column_stack([stream[0][0]*2, stream[0][0]*2+1]).ravel()
        truth = np.repeat(stream[1][0], 2)
        counts = np.zeros_like(visits)
        np.add.at(counts, (stream[0], stream[1]), 1)
        visits += counts
        represented = counts.sum(1) > 0
        records = {
            "systems": int(represented.sum()),
            "covered_weight": int(weights[represented].sum()),
            "sampled_system_name_pairs": int(np.count_nonzero(counts)),
            "draws": fingerprint(pins(stream)),
            "initial": fingerprint(manifest(initialization)),
        }
        for method in MODES:
            reconstructed = None
            if not quick:
                reconstructed = replay(seed, method, words, stream, banks, cache)
            params, trace, counts = training_record(
                folder, seed, method, words, stream, initialization
            )
            view = method if method in VIEWS else "joint"
            verify_first(initialization, banks[view].batch(selected), trace, method,
                         words[selected], truth, stream[2][0])
            if counts:
                group = sample_tallies[method]
                for k in ("wins", "purchases"):
                    group[k] += counts[k]
                group["stops"] = [a+b for a, b in zip(group["stops"], counts["stops"], strict=True)]
            actual = {"fit": manifest(params), "training": manifest(trace)}
            if reconstructed is not None:
                for field, data in actual.items():
                    compare(data, reconstructed[field], f"{method}-{seed} {field}")
            for i in np.flatnonzero(trace["norm"] + 1.e-6 > 1.0):
                clipping[method].append([seed, int(i)])
            records[method] = fingerprint(actual)
        ledger[str(seed)] = records
        print(f"Checked all five training records for seed {seed}", file=sys.stderr, flush=True)
    presentations = len(seeds)*steps*64
    for group in sample_tallies.values():
        require(sum(group["stops"]) == presentations, "sampled episode count")
        require(sum(i*t for i, t in enumerate(group["stops"], 1)) == group["purchases"],
                "number of purchases")
        require(sum(group["stops"][:2]) <= group["wins"] <= presentations, "terminal rewards")
    require(int(visits.sum())*2 == presentations, "sampling frequency")
    return {
        "pair_draws": int(visits.sum()),
        "distinct_representatives": int(np.count_nonzero(visits.sum(1))),
        "distinct_sampled_system_name_pairs": int(np.count_nonzero(visits)),
        "protocol": PLAN,
        "scripts": SCRIPTS,
        "population": PROJECTION,
        "coverage": population,
        "fits": len(seeds)*len(MODES),
        "updates": len(seeds)*len(MODES)*steps,
        "sampled_episodes": (len(MODES)-len(VIEWS))*presentations,
        "integrated_menus": len(VIEWS)*presentations,
        "first_batch_derivatives": len(seeds)*len(MODES)*540,
        "clipped_seed_and_step_index": clipping,
        "sampled": sample_tallies,
        "seeds": ledger,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    parser.add_argument("--pilot", action="store_true", help="eight updates, seed 233")
    parser.add_argument("--emit", action="store_true", help="skip comparison with receipt.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true",
                       help="omit the Adam refits, still check first gradients and logged evidence")
    group.add_argument("--cache", type=Path, help="memoize complete refits in a trusted directory")
    opts = parser.parse_args()
    report = verify(opts.folder, cache=opts.cache, pilot=opts.pilot, quick=opts.quick)
    if not (opts.pilot or opts.emit):
        same(report, decode(Path(__file__).with_name("receipt.json").read_bytes()), "receipt changed")
    if opts.quick:
        print("Skipped optimizer replay. Verified logs and first updates only.", file=sys.stderr)
    else:
        print("All optimizer replays match the archived tensors.", file=sys.stderr)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
