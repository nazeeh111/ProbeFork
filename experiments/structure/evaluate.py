"""Evaluate after all data controls and optimizer runs have been sealed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import catalog
from experiments.merge import load, write_npz
from experiments.placement.generate import verify
from experiments.placement.model import actors
from experiments.placement.train import examples
from experiments.refinement.copies import bind_priority, execute
from experiments.refinement.tree import build, greedy, roster
from experiments.temperature.data import save_json
from probefork import Utility
from .data import METHODS, POOLS, PROTOCOL, SEEDS, require, sha
from .train import closure


def heads(folder):
    policies = {}
    for method in METHODS:
        for pool in POOLS:
            for seed in SEEDS:
                key = f"{method}-{pool}-{seed}"
                param = load(folder/f"fit/{key}.npz")
                policies[key] = Utility(*param["weight"][0].tolist(), param["bias"].item())
    for seed in SEEDS:
        initial = actors(seed, "initial")
        policies[f"initial-{seed}"] = Utility(*initial.weight.detach()[0].tolist(),
                                              initial.bias.detach().item())
    policies.update(hand=Utility(3, 1, -2), flat=Utility(3, 0, -1))
    require(len(policies) == (len(METHODS)*len(POOLS)+1)*len(SEEDS)+2, "wrong roster")
    # On every nonempty Fixed history, including counterfactual histories,
    # each remaining name occurs twice. Both controls are exactly equal there.
    require((policies["hand"].a, policies["hand"].b + policies["hand"].c)
            == (policies["flat"].a, policies["flat"].b + policies["flat"].c), "different scores")
    for n in range(1, 17):
        require(abs(policies["hand"](2*n, n) - policies["flat"](2*n, n)) < 1e-14,
                "departed from the fixed-setting symmetry")
    require(policies["hand"].sign.counterexample(2) is None
            and policies["flat"].sign.counterexample(2) is not None,
            "broken two-setting counterexample")
    return policies


def devices(data):
    receipt = json.loads((data/"receipt.json").read_bytes())
    rows = list(catalog.records(data/"aperture.jsonl.gz"))
    require(receipt["plan"] == PROTOCOL and receipt["training"] == sha(data/"training.json")
            and catalog.digest(rows) == receipt["aperture"] and len(rows) == 320, "wrong catalog")
    for i, row in enumerate(rows):
        require(row["id"] == f"aperture-{i:05d}", "test order")
        verify(row)
    rng = np.random.default_rng(261412)
    priorities = np.array([rng.permutation(7) for _ in rows], dtype=np.int8).repeat(2, axis=0)
    q = np.asarray([r["forced"] for r in rows], dtype=np.int16)
    require(np.all(q.sum(1).max(-1) < q.max(-1).sum(-1)), "missing conflict")
    return dict(columns=examples(rows), ids=np.asarray([r["id"] for r in rows]),
                priority=priorities, forced=q)


def decide(banks, policies, d, chunk=24):
    installed = banks["columns"]
    columns = installed[:, 0] | (installed[:, 1] << 16)
    graph = build(columns.tolist(), 16, 3)
    batches = []
    tags = list(policies)
    for i in range(0, len(tags), chunk):
        models = {name: policies[name] for name in tags[i:i+chunk]}
        ties = greedy(graph, roster(models), 3, copies=d)
        actions = bind_priority(ties, graph, banks["priority"])
        batches.append(execute(actions, columns, models, d))
    outputs = {k: np.concatenate([v[k] for v in batches], axis=1) for k in batches[0]}
    first = outputs["actions"][:, :, 0]
    q = banks["forced"].reshape(len(columns), 7)
    allowed = np.take_along_axis(q, first.astype(int), axis=1)
    require(first.min() >= 0 and np.all(outputs["specimen"].sum(-1) <= allowed),
            "impossible result")
    return {**banks, "roster": np.asarray(tags), "weights": roster(policies),
            "continuation": allowed, **outputs}


def run(folder, data, check=False):
    closure(folder, data)
    policies = heads(folder)
    banks = devices(data)
    archives = {}
    for d in (1, 2):
        arrays = decide(banks, policies, d)
        path = folder/f"deployment/{d}.npz"
        require(not check or path.exists(), "missing deployment file", path)
        write_npz(path, **arrays)
        archives[str(d)] = sha(path)
        print(d, "copies,", arrays["specimen"].size, "trajectories", flush=True)
    source = Path(__file__)
    code = (source, source.parents[1]/"refinement/copies.py", source.parents[1]/"refinement/tree.py")
    info = dict(protocol=PROTOCOL, fits=sha(folder/"fitted.json"), catalog=sha(data/"receipt.json"),
                programs={p.name: sha(p) for p in code}, archives=archives)
    save_json(folder/"evaluation.json", info, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.folder, args.data or args.folder/"data", args.check)
