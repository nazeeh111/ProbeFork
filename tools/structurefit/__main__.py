"""Compare the complete independent refit with the archived training inventory."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tools.placementfit.__main__ import compare, fingerprint, read, signature
from tools.placementfit.cells import digest, require
from tools.placementfit.fit import init

from . import HERE, METHODS, POOLS, PROTOCOL, REFERENCE, SEEDS, SIZE, STEPS
from .audit import audit
from .reconstruct import design, record, schedule

TAGS = {f"{method}-{pool}-{seed}" for method in METHODS for pool in POOLS for seed in SEEDS}


def inventory(folder, extension, expected):
    found = {f.stem for f in folder.glob(f"*.{extension}")}
    require(found == expected, folder, "inventory", expected - found, found - expected)


def check_report(report, root, tag, seed, method, pool, cost):
    config = report["config"]
    expected = dict(method=method, pool=pool, seed=seed, steps=STEPS, batch=32,
                    protocol=PROTOCOL, inputs=digest((root / "data/training.json").read_bytes()),
                    draws=digest((root / f"draws/{seed}.npz").read_bytes()))
    require(all(config[k] == value for k, value in expected.items()), tag, "configuration")
    for key in ("cpu", "wall"):
        require(np.isfinite(report[key]) and report[key] > 0, tag, key)
    require(report["purchases"] == cost, tag, "purchases")
    for folder in ("fit", "training"):
        require(
            report[folder] == digest((root / folder / f"{tag}.npz").read_bytes()),
            tag,
            folder,
            "archive digest",
        )
    return report["numpy"], report["torch"]


def validate(folder, root, path):
    source, metadata = design(path)
    if folder is not None:
        require(folder.resolve() != root.resolve(), "compare distinct folders")
        require(json.loads((folder / "design.json").read_bytes()) == metadata, "refit inputs")
        complete = json.loads((folder / "complete.json").read_bytes())
        require(complete.keys() == TAGS, "refit incomplete")
        inventory(folder / "fits", "npz", TAGS)
    inputs = root / "data/inputs.npz"
    training = json.loads((root / "data/training.json").read_bytes())
    require(training["plan"] == PROTOCOL and training["input"] == digest(inputs.read_bytes()),
            "input inventory")
    compare(source, read(inputs), "inputs")
    inventory(root / "draws", "npz", {str(s) for s in SEEDS})
    for category in ("fit", "training", "reports"):
        inventory(root / category, "json" if category == "reports" else "npz", TAGS)
    totals = Counter(systems=SIZE, circuit_responses=SIZE * 2 * 7 * 16, input_arrays=len(source))
    seed_digests = {}
    versions = set()
    gradient_error = drift = 0.0
    for seed in SEEDS:
        draws, _ = schedule(seed)
        code = compare(draws, read(root / f"draws/{seed}.npz"), f"schedule {seed}")
        run = signature([metadata, code])
        totals.update(draw_arrays=len(draws))
        evidence = {"draws": code}
        for method in METHODS:
            for pool in POOLS:
                tag = f"{method}-{pool}-{seed}"
                weights = read(root / f"fit/{tag}.npz")
                trace = read(root / f"training/{tag}.npz")
                if folder is not None:
                    local, stamp = record(folder, tag, run)
                    require(stamp == complete[tag], tag, "fit changed after closure")
                    fitted = {k: local.pop(k) for k in ("weight", "bias")}
                    compare(fitted, weights, tag)
                    compare(local, trace, tag)
                cost = audit(method, source[pool], draws, weights, trace)
                if pool == "fixed":
                    # Every nonempty Fixed cell depends on b and c only through b+c.
                    initial = init(seed, method)
                    before = initial["weight"][0, 1].item() - initial["bias"][0].item()
                    after = weights["weight"][0, 1].item() - weights["bias"][0].item()
                    drift = max(drift, abs(before - after))
                    for stage in ("first", "last"):
                        _, b, c = trace[stage].tolist()
                        gradient_error = max(gradient_error, abs(b - c))
                report = json.loads((root / f"reports/{tag}.json").read_bytes())
                versions.add(check_report(report, root, tag, seed, method, pool, cost))
                evidence[tag] = [fingerprint(weights), fingerprint(trace)]
                totals.update(
                    fits=1,
                    steps=STEPS,
                    presentations=32 * STEPS,
                    weights=3,
                    gradient_entries=6,
                    fit_arrays=len(weights),
                    training_arrays=len(trace),
                )
                if cost is None:
                    totals.update(integrated_fits=1, integrated_returns=32 * STEPS)
                else:
                    totals.update(sampled_fits=1, sampled_episodes=64 * STEPS, purchases=cost)
        seed_digests[str(seed)] = signature(evidence)
        print("Checked seed", seed, flush=True)
    return {
        "protocol": metadata["protocol"],
        "canonical_training": metadata["canonical_training"],
        "inputs": {k: digest(v.tobytes()) for k, v in source.items()},
        "versions": sorted(versions),
        "counts": dict(totals),
        "seed_digests": seed_digests,
        "fixed": {
            "max_first_or_last_gradient_difference_b_c": gradient_error,
            "max_abs_change_in_b_minus_c": drift,
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, help="completed independent refits")
    cli.add_argument(
        "--fingerprints", action="store_true", help="check the receipt without training"
    )
    cli.add_argument("--reference", type=Path, default=REFERENCE)
    cli.add_argument("--train", type=Path, help="override reference/data/train.jsonl.gz")
    cli.add_argument("--save", type=Path, help="create a new comparison receipt")
    args = cli.parse_args()
    if args.fingerprints and (args.folder or args.save):
        cli.error("--fingerprints is read-only and uses no refit directory")
    if not args.fingerprints and not args.folder:
        cli.error("supply a refit directory or use --fingerprints")
    path = args.train or args.reference / "data/train.jsonl.gz"
    if not args.save:
        saved = json.loads((HERE / "receipt.json").read_bytes())
    comparison = validate(args.folder, args.reference, path)
    text = json.dumps(comparison, sort_keys=True, indent=2) + "\n"
    if args.save:
        with args.save.open("x") as f:
            f.write(text)
    else:
        require(json.loads(text) == saved, "saved receipt mismatch")
    if args.fingerprints:
        print("Checked archived arrays against earlier fingerprints. No refitting performed.")
    print(json.dumps(comparison["counts"], sort_keys=True))
