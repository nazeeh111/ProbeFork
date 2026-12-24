"""Small reproducible CPU experiment on freshly generated mechanisms.

From a checkout install the 'train' extra, build with python -m
experiments.native, then run python -m examples.train_transfer work/my-run.
The resulting estimates are local diagnostics outside the principal study.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from experiments import catalog, evaluate, stats, train
from experiments.merge import write_npz
from experiments.smol import Bank

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (3, 4)


def make_systems(domain, start, count, mode, systems, fingerprints):
    """No training on evaluation systems or duplicate tables up to the screening invariant."""
    data = []
    for seed in range(start, start + 10 * count):
        r = catalog.example(seed, domain, mode, 16, 6, 3, "paired")
        lookup = set(r["invariants"].values())
        if r["system"] in systems or not lookup.isdisjoint(fingerprints):
            continue
        catalog.verify_record(r)
        r["id"] = f"{domain}-{seed}"
        systems.add(r["system"])
        fingerprints.update(lookup)
        data.append(r)
        if len(data) == count:
            return data
    raise LookupError("insufficient disjoint systems for the requested cohort")


def run(out, *, seed=313, systems=32, test=8, steps=48, mode="train"):
    if min(systems, test, steps) < 1 or min(seed, 2**31 - 1 - seed) < 0:
        raise ValueError("use positive counts and a nonnegative 31-bit seed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    # Never replace evidence from a previous run.
    out.mkdir(parents=True, exist_ok=False)
    identities, seen = set(), set()
    learn = make_systems("circuit", 71000000 + seed, systems, "train", identities, seen)
    target = make_systems("optics", 81000000 + seed, test, mode, identities, seen)
    data = out / "circuit.jsonl.gz"
    catalog.pack(data, learn)
    catalog.pack(out / "optics.jsonl.gz", target)
    path = ROOT / "results/models/smol-bank.npz"
    spec = dict(
        diagnostic=True,
        seed=seed,
        systems=systems,
        test=test,
        steps=steps,
        mode=mode,
        horizons=HORIZONS,
        pairs_per_step=24,
        bank_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    (out / "run.json").write_text(json.dumps(spec, indent=2) + "\n")
    with np.load(path, allow_pickle=False) as f:
        bank = Bank(*(torch.from_numpy(f[k]) for k in Bank._fields))
    n, pairs = train.read_pairs(data)
    modes = ["smol", "smol_standard"]
    for method in modes:
        train.train(
            method,
            seed,
            n,
            pairs,
            out / "weights",
            bank=bank,
            steps=steps,
            horizons=HORIZONS,
            batch=24,
        )
    # Check both final policies and a freshly reconstructed initialization.
    models = [
        model
        for model in evaluate.load_agents(out / "weights", modes, [seed])
        if model[2].startswith("smol") or model[0].startswith("smol_init:")
    ]
    if len(models) != 3:
        raise ValueError("incomplete comparison")
    records = []
    for h in HORIZONS:
        samples = []
        for arm in ("left", "right"):
            block = evaluate.panel(target, arm, h, models, [seed])
            write_npz(out / f"{arm}-{h}.npz", **block)
            samples.append(stats.outcomes(block))
        for policy, ix in stats.groups(block["names"]).items():
            score = stats.avg(*samples)
            records.append(
                dict(budget=h, policy=policy, **{k: float(x[ix].mean()) for k, x in score.items()})
            )
    with (out / "diagnostic.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("Diagnostic only. All candidate truths on both new optical arms.")
    print(f"{'Budget':>6}  {'Policy':<15}  {'Certified':>9}  {'Tests':>5}")
    for row in records:
        print(f"{row['budget']:6}  {row['policy']:<15}  {row['success']:9.2%}  {row['tests']:5.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="a new output directory")
    p.add_argument("--seed", type=int, default=313)
    p.add_argument("--systems", type=int, default=32, help="training circuits")
    p.add_argument("--test", type=int, default=8, help="held-out optical systems")
    p.add_argument("--steps", type=int, default=48, help="updates per learner")
    p.add_argument(
        "--mode",
        choices=("train", "structure", "mechanism"),
        default="train",
        help="optical generator, with fresh masks in every mode",
    )
    run(**vars(p.parse_args()))
