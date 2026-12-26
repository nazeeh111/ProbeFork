"""Crossed inference and accounting for every archived unknown-instrument episode."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.merge import load
from .data import require, sha
from .evaluate import TEST, INITIAL
from .model import MODES, SEEDS, SAMPLED
from .references import RULES
from .train import PROTOCOL

ACTORS = (*INITIAL, *MODES)
PRIMARY = (("specimen", "assisted"), ("own", "informed"), ("specimen", "joint"),
           ("specimen", "masked"))
SECONDARY = (("specimen", "initial"), ("own", "initial"), ("partner", "own"),
             ("specimen", "rollout"), ("specimen", "entropy"), ("specimen", "edge"),
             ("specimen", "specimen_opt"), ("assisted", "assisted_opt"),
             ("joint", "joint_opt"), ("own", "specimen"), ("specimen", "fixed"))
GOALS = ("specimen", "assisted", "joint")


def save(path, value, check):
    if path.exists() or check:
        require(path.read_bytes() == value, "analysis drift", path)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as output:
            output.write(value)


def csv_content(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def decode(label):
    if label in RULES:
        return (label+"_opt" if label in GOALS else label), None
    name, seed = label.split("-")
    require(name in ACTORS and int(seed) in (*SEEDS, 257), "bad roster")
    return name, int(seed)


def counts(source):
    """All rates except the two assumed-setting fractions have 32 worlds per system."""
    out = {k: source[k].sum(2) for k in (*GOALS, "spent", "identified")}
    out["ambiguity"] = out["joint"]-out["identified"]
    out["assisted_only"] = out["assisted"]-out["specimen"]
    for key, low in (("assumed_claim", 2), ("unsupported", 3), ("false_name", 4)):
        out[key] = sum((source[f"assumed_{side}"] >= low).sum(2)
                       for side in ("left", "right"))/2
    # Count actual uses, including after the opening. A test is never repeated.
    x = source["columns"]
    slot = (x[:, 0] != x[:, 1]).argmax(1)
    tests = x[:, 0] | (x[:, 1] << 16)
    size = len(slot)
    trees = source["actions"]
    out["opens_changed"] = 32*(trees[:, :, 0] == slot[None, :])
    out["uses_changed"] = np.zeros(trees.shape[:2], dtype=np.int64)

    def use(node, live):
        j = trees[:, :, node]
        out["uses_changed"][:] += (j == slot[None, :])*np.bitwise_count(live)
        if node < 3:
            group = np.where(j >= 0, live, 0)
            yes = group & tests[np.arange(size), np.maximum(0, j)]
            use(2*node+1, group ^ yes)
            use(2*node+2, yes)

    use(0, np.full(trees.shape[:2], 2**32-1, np.int64))
    require(np.all(out["opens_changed"] <= out["uses_changed"])
            and out["uses_changed"].max() <= 32, "changed slot usage")
    return out


def multiplicities(rng, draws, n):
    indices = rng.integers(0, n, (draws, n), dtype=np.int64)
    return np.bincount((indices+n*np.arange(draws)[:, None]).ravel(),
                       minlength=draws*n).reshape(draws, n).astype(np.int32)


def estimates(diff, seeds, systems, alpha):
    """Weight in integer units, then divide once, including repeated indices."""
    d = np.asarray(diff, np.int32)
    require(np.array_equal(d, diff) and d.shape == (seeds.shape[1], systems.shape[1]),
            "need full integer contrasts")
    values = ((seeds.astype(np.float64) @ d)*systems).sum(1)/(32*d.size)
    lo, hi = np.quantile(values, [alpha/2, 1-alpha/2], method="linear")
    return dict(difference=float(d.mean()/32), low=float(lo), high=float(hi),
                positive=int((d.sum(1)>0).sum()), coverage=1-alpha)


def table_lines(key, source, seeds, rows, aggregate):
    pairs = [decode(x) for x in source["roster"]]
    totals = counts(source)
    grouped = {}
    for name in dict.fromkeys(x for x, _ in pairs):
        subset = [i for i, (k, _) in enumerate(pairs) if k == name]
        actual = tuple(pairs[i][1] for i in subset)
        require(actual in ((None,), seeds), "incomplete policy coverage")
        batch = {k: v[subset] for k, v in totals.items()}
        grouped[name] = batch
        for i, seed in enumerate(actual):
            row = dict(cohort=key, policy=name, seed=seed, worlds=len(source["ids"])*32)
            rows.append(dict(**row, **{k: v[i].mean()/32 for k, v in batch.items()}))
        numbers = {k: v.mean()/32 for k, v in batch.items()}
        spend = numbers["spent"]
        aggregate.append(dict(cohort=key, policy=name, systems=len(source["ids"]),
                              seeds=0 if actual == (None,) else len(subset), **numbers,
                              yield_per_test=numbers["specimen"]/spend if spend else ""))
    return grouped


def paired(key, source, groups, rng, draws, n):
    ns = len(source["ids"])
    a = multiplicities(rng, draws, n)
    b = multiplicities(rng, draws, ns)
    for left, right in (*PRIMARY, *SECONDARY):
        main = key == "aperture" and (left, right) in PRIMARY
        diff = groups[left]["specimen"]-groups[right]["specimen"]
        stats = estimates(diff, a, b, .05/4 if main else .05)
        yield dict(cohort=key, left=left, right=right, primary=main, **stats)


def analyze(folder, pilot=False, check_only=False):
    manifest = json.loads((folder/"evaluation.json").read_bytes())
    require(manifest["plan"] == PROTOCOL, "plan mismatch")
    seeds = (257,) if pilot else SEEDS
    require(manifest["seeds"] == list(seeds), "seeds")
    for rel, digest in manifest["archives"].items():
        require(sha(folder/rel) == digest, "deployment archive mismatch", rel)
    draws = 64 if pilot else 20000
    rows, summary, tests, optima, exposure = [], [], [], [], []
    for seed in seeds:
        path = folder / f"draws/{seed}.npz"
        sample = load(path)
        for mode in MODES:
            name = f"{mode}-{seed}"
            file = folder / f"reports/{name}.json"
            require(sha(file) == manifest["reports"][name], "training report mismatch", name)
            info = json.loads(file.read_bytes())
            for group in ("training", "fit"):
                require(sha(folder / f"{group}/{name}.npz") == info[group], "training digest")
            require(sha(path) == info["config"]["draws"], "draws")
            exposure.append(dict(policy=mode, seed=seed, updates=manifest["steps"],
                                 systems_seen=len(np.unique(sample["systems"])),
                                 presentations=sample["systems"].size,
                                 episodes=2*sample["systems"].size if mode in SAMPLED else 0,
                                 purchases=info["purchases"], cpu=info["cpu"], wall=info["wall"]))
    rng = np.random.default_rng(250152)
    for key in (("pilot",) if pilot else TEST):
        source = load(folder/f"deployment/{key}.npz")
        require(list(source["roster"]) == manifest["labels"], "deployment labels")
        groups = table_lines(key, source, seeds, rows, summary)
        tests.extend(paired(key, source, groups, rng, draws, len(seeds)))
        opt = load(folder/f"reference/{key}.npz")
        optima.append(dict(cohort=key, systems=len(source["ids"]),
                           **{k: v.mean()/32 for k, v in opt.items()},
                           incompatible=int((opt["specimen"]>opt["high"]).sum()),
                           cheap_incompatible=int((opt["specimen"]>opt["cheap_high"]).sum()),
                           any_loss=int((opt["specimen"]>opt["low"]).sum()),
                           assisted_gain=int((opt["assisted"]>opt["specimen"]).sum())))
    files = dict(per_seed=rows, summary=summary, contrasts=tests, optima=optima, training=exposure)
    for label, lines in files.items():
        save(folder/f"tables/{label}.csv", csv_content(lines), check_only)
    decisions = {r["left"]+"-"+r["right"]: r["low"] > 0 for r in tests if r["primary"]}
    require(len(decisions) == (0 if pilot else 4), "contrast count")
    output = dict(protocol=PROTOCOL, bootstrap=draws, seed=250152,
                  decisions=decisions, evaluation=sha(folder/"evaluation.json"))
    save(folder/"tables/decision.json", (json.dumps(output, indent=2, sort_keys=True)+"\n").encode(),
         check_only)
    print("Validated", len(rows), "method records and", len(tests), "contrasts")
    for row in tests:
        if row["primary"]:
            print(row)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    analyze(args.folder, args.pilot, args.check)
