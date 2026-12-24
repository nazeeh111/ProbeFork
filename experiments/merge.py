"""Join evaluation batches, verify their producers and replay the evidence."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import provenance
from .provenance import META
from .provenance import REFERENCES as REPEATED


def load(path):
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != len(set(f.files)):
            raise ValueError(f"duplicate arrays in {path}")
        return {k: f[k] for k in f.files}


def write_npz(path, **data):
    """Idempotent. Never silently change the contents of a completed study."""
    def matches(saved):
        return saved.keys() == data.keys() and all(
            saved[k].dtype == np.asarray(v).dtype and np.array_equal(saved[k], v)
            for k, v in data.items()
        )

    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if not matches(load(path)):
            raise ValueError(f"incompatible rerun at {path}")
        return
    tmp = path.with_suffix(".partial.npz")
    if not tmp.exists():
        with tmp.open("xb") as sink:
            np.savez_compressed(sink, **data)
    if not matches(load(tmp)):
        raise ValueError(f"saved arrays differ at {tmp}")
    tmp.rename(path)


def combine(parts):
    if not parts:
        raise ValueError("no input parts")
    first = parts[0]
    count = len(REPEATED)
    if list(first["names"][:count]) != REPEATED:
        raise ValueError("incomplete reference policies")
    for part in parts:
        if (sorted(part) != sorted(META + provenance.OUTPUTS)
                or len(part["names"]) <= count
                or any(len(part[k]) != len(part["names"]) for k in ("traces", "live"))):
            raise ValueError("incomplete policy batch")
        if any(not np.array_equal(part[k], first[k]) for k in META):
            raise ValueError("mismatched panels or oracles")
        for k in provenance.OUTPUTS:
            if not np.array_equal(part[k][:count], first[k][:count]):
                raise ValueError("mismatched classical or random trajectories")
    result = {key: first[key] for key in META}
    for key in provenance.OUTPUTS:
        result[key] = np.concatenate([first[key]] + [d[key][count:] for d in parts[1:]])
    if len(set(result["names"])) != len(result["names"]):
        raise ValueError("overlapping seeds")
    return result


def check(d, rows, budget, arm, *, seeds=None, ledger=None, models=None):
    """Match all policy blocks to a verified replay or rescore the supplied checkpoints."""
    run, spec = provenance.design()
    seeds = run["seeds"] if seeds is None else seeds
    if not rows:
        raise ValueError("empty oracle records")
    name = rows[0]["id"].rsplit("-", 1)[0]
    if name not in spec:
        raise ValueError("unknown evaluation cohort")
    cfg = spec[name]
    if models is None:
        if ledger is None:
            ledger = provenance.validate_ledger()
        provenance.authenticate(d, ledger, run, name, cfg, budget, arm, seeds)
    else:
        from .evaluate import eval_panel, match_archive

        file = provenance.identity(d, run, name, cfg, budget, arm, seeds)
        fresh = eval_panel(cfg["n"], d["columns"], budget, models, seeds)
        match_archive({k: d[k] for k in fresh}, fresh, file)
    provenance.match_oracles(d, rows, budget, arm)

    from .evaluate import replay

    n = cfg["n"]
    cols, q = d["columns"], d["q"]
    total = Counter()
    for name, paths, expected in zip(d["names"], d["traces"], d["live"], strict=True):
        live, cell, spent = replay(n, cols, paths)
        if not np.array_equal(cell, d["cell"]) or not np.array_equal(live, expected):
            raise ValueError("inconsistent terminal report")
        wins = (live == cell).sum(1)
        root = paths[:, 0, 0].astype(int)
        best_after = q[np.arange(len(cols)), root + 1]
        best_after = np.where(root == -1, (cell[:, 0] == (1 << n) - 1) * n, best_after)
        if np.any(wins > best_after) or np.any(best_after > q[:, 0]):
            raise ValueError("beats the optimal continuation")
        if name == "oracle" and (not np.array_equal(wins, q[:, 0]) or
                                 not np.array_equal(spent.sum(1), d["cost"][:, 0])):
            raise ValueError("exact policy missed optimum")
        if name == "fixed" and not np.array_equal(wins, d["fixed"]):
            raise ValueError("fixed policy missed its planned value")
        total.update(episodes=live.size, tests=int(spent.sum()), certificates=int(wins.sum()))
    return total


def stream(path):
    with gzip.open(path, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def rescore_agents(checkpoints, run, seeds):
    """Keep PyTorch optional for ledger-based table analysis."""
    import torch

    from .evaluate import load_agents

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return load_agents(checkpoints, run["modes"], seeds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("oracles", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.add_argument("--cohorts", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", help="ordered diagnostic subset of study seeds")
    p.add_argument("--results", type=Path, default=provenance.RESULTS,
                   help="root of the ledger and its inputs")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--ledger", type=Path, help="override the verified ledger location")
    source.add_argument("--checkpoints", type=Path, help="rescore fresh runs without a ledger")
    args = p.parse_args()
    run, spec = provenance.design()
    seeds = provenance.ordered_seeds(run, args.seeds or run["seeds"])
    cohorts = args.cohorts or list(spec)
    if len(cohorts) != len(set(cohorts)) or set(cohorts) - spec.keys():
        p.error("expected distinct configured cohorts")
    if seeds != run["seeds"]:
        print("Diagnostic subset of seeds", seeds, flush=True)
    models = ledger = None
    if args.checkpoints is None:
        ledger = provenance.validate_ledger(args.results, args.ledger)
    else:
        models = rescore_agents(args.checkpoints, run, seeds)
    total = Counter()
    for cohort in cohorts:
        path = args.oracles / f"{cohort}-34.jsonl.gz"
        if ledger and provenance.sha(path.read_bytes()) != ledger["inputs"][f"oracles/{path.name}"]:
            raise ValueError(f"wrong oracle archive {path}")
        rows = stream(path)
        for budget in run["horizons"]:
            batch = [r for r in rows if r["budget"] == budget]
            if (len(batch) != spec[cohort]["count"]
                    or batch[0]["id"] != f"{cohort}-00000"):
                raise ValueError("wrong or incomplete evaluation cohort")
            for arm in provenance.arms(spec[cohort]):
                file = f"{cohort}-{budget}-{arm}.npz"
                result = combine([load(part / file) for part in args.parts])
                subtotal = check(result, batch, budget, arm, seeds=seeds, ledger=ledger, models=models)
                total.update(subtotal)
                write_npz(args.out / file, **result)
                print(file, dict(subtotal), flush=True)
    print(json.dumps(dict(total), sort_keys=True))


if __name__ == "__main__":
    main()
