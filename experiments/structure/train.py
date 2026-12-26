"""Refit two frozen algorithms, varying only the training input."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from experiments import catalog
from experiments.merge import load, write_npz
from experiments.placement.model import actors, geometry, schedules, STEPS, BATCH
from experiments.placement.train import learn, parameters, sources as prior
from experiments.temperature.data import save_json
from .data import HERE, METHODS, POOLS, PROTOCOL, SEEDS, controls, plan, require, sha


def sources():
    plan()
    shared = prior()
    return dict(previous=shared, local={name: sha(HERE/name) for name in
                                      ("PROTOCOL.md", "data.py", "train.py")})


def read_pools(data):
    entry = json.loads((data/"training.json").read_bytes())
    cases = list(catalog.records(data/"train.jsonl.gz"))
    require(entry["plan"] == PROTOCOL and len(cases) == 1024
            and entry["input"] == sha(data/"inputs.npz")
            and entry["train"] == catalog.digest(cases), "wrong inputs")
    actual = load(data/"inputs.npz")
    require(set(actual) == set(POOLS), "unexpected pools")
    for k, m in controls(cases).items():
        require(actual[k].dtype == m.dtype and np.array_equal(actual[k], m),
                "different generated pool", k)
    return actual


def draw_file(folder, seed):
    draw = schedules(seed)["natural"]
    write_npz(folder/f"draws/{seed}.npz", natural_indices=draw.indices.numpy(),
              natural_names=draw.names.numpy(),
              natural_gumbel=np.frombuffer(sha256(draw.gumbel.numpy().tobytes()).digest(),
                                           dtype=np.uint8))
    return draw


def configuration(folder, method, pool, seed, inputs, source):
    return dict(method=method, pool=pool, seed=seed, protocol=PROTOCOL, inputs=inputs,
                source=source, steps=STEPS, batch=BATCH, draws=sha(folder/f"draws/{seed}.npz"))


def check(folder, label, config):
    entry = json.loads((folder/f"reports/{label}.json").read_bytes())
    require(entry["config"] == config, "wrong configuration", label)
    for item in ("fit", "training"):
        require(entry[item] == sha(folder/f"{item}/{label}.npz"), "file integrity", label)
    return entry


def fit(folder, data, seeds, *, refit=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(seeds and len(set(seeds)) == len(seeds) and set(seeds) <= set(SEEDS),
            "invalid seed block")
    source = sources()
    matrices = read_pools(data)
    inputs = sha(data/"training.json")
    # One input bank in memory at a time. Initializations and schedules are
    # common across banks. Report files mark the last verified optimizer step.
    for pool, columns in matrices.items():
        start = process_time()
        bank = geometry(columns)
        print(pool, "projected in", round(process_time()-start, 3), "CPU s", flush=True)
        for seed in seeds:
            draw = draw_file(folder, seed)
            for method in METHODS:
                label = f"{method}-{pool}-{seed}"
                path = folder/f"reports/{label}.json"
                cfg = configuration(folder, method, pool, seed, inputs, source)
                old = check(folder, label, cfg) if path.exists() else None
                if old and not refit:
                    print("Verified", label, flush=True)
                    continue
                model = actors(seed, method)
                cpu0, wall0 = process_time(), perf_counter()
                hist = learn(model, bank, method, draw)
                cpu, wall = process_time()-cpu0, perf_counter()-wall0
                params = parameters(model)
                require(all(np.isfinite(v).all() for v in params.values())
                        and sum(v.size for v in params.values()) == 3, "coefficients")
                require(sources() == source, "source modified")
                write_npz(folder/f"fit/{label}.npz", **params)
                write_npz(folder/f"training/{label}.npz", **hist)
                spent = int((hist["actions"] >= 0).sum()) if method == "sample" else None
                entry = dict(config=cfg, fit=sha(folder/f"fit/{label}.npz"),
                             training=sha(folder/f"training/{label}.npz"), purchases=spent,
                             cpu=old["cpu"] if old else cpu, wall=old["wall"] if old else wall,
                             torch=str(torch.__version__), numpy=np.__version__)
                save_json(path, entry, False)
                check(folder, label, cfg)
                print(label, "checked" if old else "fitted", round(cpu, 4), "CPU s",
                      round(wall, 3), "elapsed s", flush=True)
        del bank


def closure(folder, data, *, check_only=True):
    """Catch missing or changed inputs before any holdout deployment."""
    source = sources()
    inputs = sha(data/"training.json")
    read_pools(data)
    expected = {f"{m}-{p}-{s}" for m in METHODS for p in POOLS for s in SEEDS}
    for kind, suffix in (("fit", "npz"), ("training", "npz"), ("reports", "json")):
        require({p.name for p in (folder/kind).iterdir()} == {f"{k}.{suffix}" for k in expected},
                "unexpected inventory", kind)
    require({p.name for p in (folder/"draws").iterdir()} == {f"{s}.npz" for s in SEEDS},
            "draw set")
    reports = {}
    purchases = 0
    for seed in SEEDS:
        draw_file(folder, seed)
        for method in METHODS:
            for pool in POOLS:
                label = f"{method}-{pool}-{seed}"
                cfg = configuration(folder, method, pool, seed, inputs, source)
                report = check(folder, label, cfg)
                reports[label] = sha(folder/f"reports/{label}.json")
                purchases += report["purchases"] or 0
    receipt = dict(protocol=PROTOCOL, training=inputs, files=reports, sampled_cost=purchases)
    save_json(folder/"fitted.json", receipt, check_only)
    print("Verified", len(reports), "complete fits,", purchases, "sampled purchases",
          "inventory", sha(folder/"fitted.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--data", type=Path, help="default is the data subfolder of the run")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--close", action="store_true", help="audit all fits and seal the inventory")
    args = p.parse_args()
    data = args.data or args.folder/"data"
    if args.close:
        if args.refit or args.seeds:
            p.error("the closure step needs every seed and no optimization")
        closure(args.folder, data, check_only=False)
    else:
        fit(args.folder, data, args.seeds or SEEDS, refit=args.refit)
        if not args.seeds:
            closure(args.folder, data, check_only=False)
