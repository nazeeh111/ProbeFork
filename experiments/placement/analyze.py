"""Calculate direct transfer, information ceilings and paired crossed intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.merge import load
from experiments.unknown.analyze import counts, csv_content, multiplicities, save
from experiments.unknown.data import require, sha
from .evaluate import METHODS, RULES, TEST, inventory, scalar
from .model import MODES, SAMPLED, SEEDS, STEPS, view
from .train import PROTOCOL, BATCH, HERE

PRIMARY = (("plan", "shared"), ("sample", "shared"), ("together", "plan"),
           ("together", "apart"), ("together_rl", "apart_rl"))
SECONDARY = (("plan", "initial"), ("plan", "next"), ("plan", "near"),
             ("plan", "masked"), ("plan", "default"), ("plan", "assisted"),
             ("plan", "sample"), ("plan", "net"), ("plan", "specimen"), ("plan", "hand"),
             ("plan", "replan"), ("plan", "guess"), ("sample", "replan"),
             ("sample", "initial"), ("sample", "specimen"), ("together_rl", "sample"),
             ("near", "shared"), ("next", "shared"), ("net", "shared"),
             ("masked", "shared"), ("previous", "shared"), ("together_rl", "shared"),
             ("apart_rl", "shared"))


def profiles(data):
    """Values are counts over 64 worlds, including the common ceilings."""
    scores = counts(data)
    labels = data["roster"].tolist()
    n = len(data["ids"])
    forced = data["forced"].reshape(2*n, 7)
    root = data["actions"][:, :, 0]
    available = forced[np.arange(2*n), root.clip(min=0)]
    scores["continuation"] = np.where(root >= 0, available, 0)
    require(np.all(scores["specimen"] <= scores["continuation"]), "impossible tree")
    require(np.all(scores["continuation"] <= forced.max(1)), "invalid first price")
    for name in ("low", "high"):
        scores[name] = np.concatenate((scores["specimen"][:len(RULES)], data[name]), axis=0)
    totals = {k: v.reshape(len(labels), n, 2).sum(2) for k, v in scores.items()}
    totals["switch"] = 64*(root[:, 0::2] != root[:, 1::2])
    opt = forced.max(1).reshape(n, 2).sum(1)
    totals["both_best"] = 64*(totals["continuation"] == opt)
    totals["both_solved"] = 64*(totals["specimen"] == opt)
    return totals


def summarize(key, data, rows, aggregate):
    totals = profiles(data)
    labels = data["roster"].tolist()
    units = len(data["ids"])
    groups = {}
    for tag in (*RULES, *METHODS):
        which = [i for i, x in enumerate(labels) if x.split("-")[0] == tag]
        seeds = [None if tag in RULES else int(labels[i].split("-")[1]) for i in which]
        require(len(which) == (1 if tag in RULES or key == "pilot" else 24), "missing fit", tag)
        values = {k: v[which] for k, v in totals.items()}
        groups[tag] = values["specimen"]
        for i, seed in enumerate(seeds):
            row = dict(cohort=key, policy=tag, seed=seed, systems=units,
                       identities=int(groups[tag][i].sum()), trials=units*64)
            rows.append(dict(**row, **{k: float(v[i].mean()/64) for k, v in values.items()}))
        stats = {k: float(v.mean()/64) for k, v in values.items()}
        aggregate.append(dict(cohort=key, policy=tag, systems=units,
                              seeds=len(seeds) if tag not in RULES else 0,
                              identities=int(groups[tag].sum()), trials=len(seeds)*units*64,
                              **stats, per_purchase=stats["specimen"]/stats["spent"]
                              if stats["spent"] else ""))
    return groups


def comparisons(key, groups, draws, rng):
    """Uniform seeds and blocks of 64 trials. Keep matched pairs together."""
    seeds, systems = groups["plan"].shape
    x = multiplicities(rng, draws, seeds).astype(np.float64)
    y = multiplicities(rng, draws, systems)
    for left, right in (*PRIMARY, *SECONDARY):
        primary = key == "aperture" and (left, right) in PRIMARY
        alpha = .01 if primary else .05
        delta = groups[left].astype(np.int32)-groups[right].astype(np.int32)
        require(delta.shape == (seeds, systems), "wrong unit of analysis")
        # Counts and their products are small integers. Normalize only at the end.
        sampled = ((x @ delta)*y).sum(1)/(64*delta.size)
        lo, hi = np.quantile(sampled, [alpha/2, 1-alpha/2], method="linear")
        sums = delta.sum(1)
        yield dict(cohort=key, left=left, right=right, primary=primary, coverage=1-alpha,
                   difference=float(delta.mean()/64), low=float(lo), high=float(hi),
                   positive=int((sums>0).sum()), negative=int((sums<0).sum()),
                   ties=int((sums == 0).sum()))


def certificates(roster):
    """Check the exact stored floats. The masked model lacks the required input."""
    for label, mode, model in roster:
        if view(mode) != "scalar" or mode == "previous":
            continue
        rule = scalar(model)
        w = rule.counterexample(2)
        cap = rule.limit()
        require((w is None) == (cap is None or cap >= 2), "cap disagreement")
        if cap is not None:
            require(rule.counterexample(cap+1) is not None, "cap not tight")
        yield dict(policy=mode, seed=int(label.split("-")[1]), a=rule.a, b=rule.b, c=rule.c,
                   certified=w is None, settings="unbounded" if cap is None else cap,
                   failing_worlds=w[0] if w else "", failing_repeats=w[1] if w else "")


def exposure(folder, pilot=False):
    for seed in (619,) if pilot else SEEDS:
        draw = load(folder / f"draws/{seed}.npz")
        for mode in MODES:
            name = f"{mode}-{seed}"
            report = json.loads((folder/f"reports/{name}.json").read_bytes())
            steps = 8 if pilot else STEPS
            stream = mode.removesuffix("_rl") if mode.startswith(("together", "apart")) else "natural"
            ids = draw[stream+"_indices"]
            require(ids.shape == (steps, BATCH), "sampler")
            yield dict(policy=mode, seed=seed, steps=steps, presentations=int(ids.size),
                       systems=len(np.unique(ids if stream == "natural" else ids//2)),
                       episodes=2*ids.size if mode in SAMPLED else 0, purchases=report["purchases"],
                       parameters=report["config"]["parameters"], cpu=report["cpu"],
                       wall=report["wall"])


def analyze(folder, pilot=False, check_only=False):
    manifest = json.loads((folder/"evaluation.json").read_bytes())
    require(manifest["plan"] == PROTOCOL and manifest["pilot"] == pilot, "evaluation mode")
    roster, reports = inventory(folder, pilot)
    labels = [*RULES, *(name for name, _, _ in roster)]
    require(manifest["reports"] == reports and manifest["labels"] == labels, "model identity")
    for name, digest in manifest["archives"].items():
        require(sha(folder/name) == digest, "altered trial data", name)
    for name, digest in manifest["code"].items():
        require(sha(HERE/name) == digest, "evaluation code changed", name)
    rng = np.random.default_rng(260092)
    draws = 64 if pilot else 20000
    seed_rows, aggregate, tests = [], [], []
    for key in ("pilot",) if pilot else TEST:
        data = load(folder/f"deployment/{key}.npz")
        require(data["roster"].tolist() == labels, "wrong policy order")
        groups = summarize(key, data, seed_rows, aggregate)
        tests.extend(comparisons(key, groups, draws, rng))
        del data, groups
    primary = [r for r in tests if r["primary"]]
    require(len(primary) == (0 if pilot else len(PRIMARY)), "primary family")
    decisions = {f"{r['left']}-{r['right']}": r["low"] > 0 for r in primary}
    for name, records in (("per_seed", seed_rows), ("summary", aggregate),
                          ("contrasts", tests), ("training", list(exposure(folder, pilot))),
                          ("certificates", list(certificates(roster)))):
        save(folder/f"tables/{name}.csv", csv_content(records), check_only)
    record = dict(protocol=PROTOCOL, draws=draws, seed=260092, decisions=decisions,
                  evaluation=sha(folder/"evaluation.json"), analysis=sha(Path(__file__)))
    save(folder/"tables/decision.json", (json.dumps(record, sort_keys=True, indent=2)+"\n").encode(),
         check_only)
    print("Checked", len(seed_rows), "method records and", len(tests), "crossed comparisons")
    for r in primary:
        print(r)
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    analyze(args.folder, args.pilot, args.check)
