"""Compare reconstructed schedules, every trajectory statistic, and all coefficients."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .cells import NATURAL, PLACED, PLAN, ROOT, digest, require
from .fit import MODES, SEEDS

HERE = Path(__file__).resolve().parent
SOURCE = ROOT/"experiments/placement"
TRACKED = ("DATA.md", "cohorts.json", "generate.py", "model.py", "train.py",
           "../unknown/model.py", "../unknown/train.py", "../merge.py")


def read(path):
    with np.load(path, allow_pickle=False) as z:
        require(len(set(z.files)) == len(z.files), "duplicate field", path)
        return {k: z[k] for k in z.files}


def signature(data):
    return digest(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())


def fingerprint(data):
    return signature({key: [x.shape, x.dtype.str, digest(x.tobytes())] for key, x in data.items()})


def compare(reference, actual, label):
    require(reference.keys() == actual.keys(), label, "fields")
    for key, x in reference.items():
        y = actual[key]
        require(x.shape == y.shape and x.dtype == y.dtype, label, key, "layout")
        require(np.isfinite(y).all(), label, key, "nonfinite")
        if x.tobytes() != y.tobytes():
            delta = float(np.max(np.abs(x.astype(float)-y)))
            raise ValueError(label, key, "unequal bytes", int(np.sum(x != y)), delta)
    return fingerprint(actual)


def metadata(report, path, draw, seed, mode, pilot, hashes):
    fields = dict(seed=seed, mode=mode, batch=32, steps=8 if pilot else 384,
                  parameters=240 if mode == "net" else 3, protocol=PLAN, source=hashes,
                  natural=NATURAL, placement=PLACED, pilot=pilot, draws=draw)
    require(report["config"] == fields, path, "training specification")
    for timer in ("cpu", "wall"):
        require(np.isfinite(report[timer]) and report[timer] > 0, path, timer)


def validate(copy, root, pilot=False):
    if copy is not None:
        require(copy.resolve() != root.resolve(), "compare distinct folders")
    sources = {p: digest((SOURCE/p).read_bytes()) for p in TRACKED}
    require(digest((SOURCE/"PROTOCOL.md").read_bytes()) == PLAN, "study plan")
    totals = Counter()
    seed_digests = {}
    versions = set()

    def paircheck(group, tag, hash_value=None):
        rel = f"{group}/{tag}.npz"
        original = root/rel
        if hash_value is not None:
            require(hash_value == digest(original.read_bytes()), rel, "archive hash")
        reference = read(original)
        code = (compare(reference, read(copy/rel), rel)
                if copy is not None else fingerprint(reference))
        totals[group+"_arrays"] += len(reference)
        return reference, code

    schedule = (619,) if pilot else SEEDS
    for seed in schedule:
        fingerprints = {}
        _, fingerprints["draws"] = paircheck("draws", seed)
        draw = digest((root/f"draws/{seed}.npz").read_bytes())
        for mode in MODES:
            tag = f"{mode}-{seed}"
            path = root/f"reports/{tag}.json"
            report = json.loads(path.read_bytes())
            versions.add((report["numpy"], report["torch"]))
            metadata(report, path, draw, seed, mode, pilot, sources)
            w, dh = paircheck("fit", tag, report["fit"])
            log, dt = paircheck("training", tag, report["training"])
            fingerprints[mode] = [dh, dt]
            steps = len(log["loss"])
            gradients = sum(p.size for p in w.values())
            require(steps == report["config"]["steps"] and
                    gradients == report["config"]["parameters"], tag, "dimensions")
            for stage in ("first", "last"):
                require(log[stage].size == gradients and np.linalg.norm(log[stage]) <= 1+1e-14,
                        tag, stage, "clipping")
            totals.update(fits=1, steps=steps, presentations=32*steps, weights=gradients,
                          gradient_entries=2*gradients)
            if "actions" in log:
                count = int(np.sum(log["actions"] >= 0))
                require(report["purchases"] == count, tag, "purchases")
                totals.update(sampled_fits=1, sampled_episodes=64*steps, purchases=count)
            else:
                require(report["purchases"] is None, tag, "unexpected sampled cost")
                totals.update(integrated_fits=1, integrated_returns=32*steps)
        seed_digests[str(seed)] = signature(fingerprints)
        if copy is not None:
            print("Matched seed", seed, flush=True)
    for folder, ext in (("fit", "npz"), ("reports", "json"), ("training", "npz"),
                        ("draws", "npz")):
        expect = {str(s) for s in schedule} if folder == "draws" else {
            f"{mode}-{s}" for s in schedule for mode in MODES}
        for d in ((root,) if folder == "reports" or copy is None else (copy, root)):
            found = {f.stem for f in (d/folder).glob(f"*.{ext}")}
            require(found == expect, folder, "missing or extra archives")
    return dict(protocol=PLAN, canonical_training=[NATURAL, PLACED], versions=sorted(versions),
                counts=dict(totals), seed_digests=seed_digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("copy", nargs="?", type=Path, help="independently trained files")
    parser.add_argument("--fingerprints", action="store_true",
                        help="only check the release against earlier refit fingerprints")
    parser.add_argument("--reference", type=Path, default=ROOT/"results/placement")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.fingerprints:
        if args.copy or args.pilot or args.save:
            parser.error("--fingerprints is a read-only comparison of the full archive")
    elif not args.copy:
        parser.error("provide fresh fits or use --fingerprints for the saved receipt")
    results = validate(args.copy, args.reference, args.pilot)
    raw = json.dumps(results, sort_keys=True, indent=2)+"\n"
    if args.save:
        with args.save.open("x") as file:
            file.write(raw)
    elif not args.pilot:
        expected = json.loads((HERE/"receipt.json").read_bytes())
        # Local recording times belong to the original check, never a new rerun.
        previous = expected.pop("observation")
        require(digest(raw.encode()) == previous["comparison_sha256"] and
                json.loads(raw) == expected, "receipt mismatch")
    if args.fingerprints:
        print("Archived arrays match the saved fingerprints. No new models were trained.")
    print(json.dumps(results["counts"], sort_keys=True))
