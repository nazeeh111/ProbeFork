"""Refit a complete study from its original initializations and compare every update window.

Use a fresh directory. Existing complete files there are verified against the
reference, so interrupted runs can resume at a checkpoint boundary. Copy only
trusted files into such a directory. The receipt is evidence of a rerun,
not an authentication service for arbitrary submissions.
"""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np
import safetensors
from safetensors import safe_open
import torch

from . import optimize, provenance, text_policy, train
from .catalog import canonical

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "results"
TEXT = ("smol", "qwen", "smol-rich", "qwen-rich")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensors(path):
    """Ignore only the field order of the safetensors container."""
    checksum = sha256()
    with safe_open(str(path), framework="pt", device="cpu") as file:
        checksum.update(canonical(file.metadata()).encode())
        for name in sorted(file.keys()):
            x = file.get_tensor(name)
            checksum.update(canonical([name, str(x.dtype), list(x.shape)]).encode())
            checksum.update(x.numpy().tobytes())
    return checksum.hexdigest()


def history(folder, stem):
    file = folder / (stem + ".jsonl")
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    if rows[-1].get("step") != rows[0]["config"]["steps"]:
        raise ValueError(f"incomplete log at {file}")
    times = {key: rows[-1][key] for key in ("cpu_s", "wall_s")}
    weights = folder / (stem + ".safetensors")
    if "sha256" in rows[-1] and rows[-1]["sha256"] != digest(weights):
        raise ValueError(f"checkpoint integrity mismatch at {weights}")
    for row in rows[1:]:
        for k in (*times, "sha256"):
            row.pop(k, None)
    return rows, times


def compare(ref, fresh, stem):
    x, _ = history(ref, stem)
    y, times = history(fresh, stem)
    if x != y:
        diff = next((k for k, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
        raise ValueError(f"{stem}: training histories diverged in record {diff}")
    a, b = [folder / (stem + ".safetensors") for folder in (ref, fresh)]
    if a.samefile(b):
        raise ValueError("a rerun must have its own checkpoint")
    raw = tensors(a)
    if raw != tensors(b):
        raise ValueError(f"changed tensors or checkpoint metadata in {stem}")
    return dict(
        name=stem,
        original=digest(a),
        regenerated=digest(b),
        original_log=digest(ref / (stem + ".jsonl")),
        regenerated_log=digest(fresh / (stem + ".jsonl")),
        tensors_and_metadata=raw,
        canonical_history=sha256(canonical(x).encode()).hexdigest(),
        episodes=y[-1]["episodes"],
        steps=y[-1]["step"],
        windows=len(y) - 1,
        trace=y[-1]["trace"],
        exposure=y[-1]["exposure"],
        **times,
    )


def jobs(study, fresh, selected):
    spec = json.loads((HERE / "run.json").read_text())
    if selected and (len(set(selected)) != len(selected) or set(selected) - set(spec["seeds"])):
        raise ValueError("expected distinct original seeds")
    seeds = selected or spec["seeds"]
    n, examples = train.read_pairs(ORIGINAL / "datasets/matched.jsonl.gz")
    if study == "text":
        for seed in seeds:
            for key in TEXT:
                bank = ORIGINAL / "models/text" / (key + ".npz")
                fn = partial(
                    optimize.fit_twins,
                    partial(text_policy.agent, bank),
                    key,
                    seed,
                    n,
                    examples,
                    fresh,
                    spec,
                    source=digest(bank),
                )
                yield fn, [f"{key}-{m}-{seed}" for m in ("paired", "standard")]
    else:
        provenance.validate_ledger()
        n0, ordinary = train.read_pairs(ORIGINAL / "datasets/unconditioned.jsonl.gz")
        if n0 != n:
            raise ValueError("incomparable cohorts")
        with np.load(ORIGINAL / "models/smol-bank.npz", allow_pickle=False) as f:
            bank = train.Bank(*(torch.from_numpy(f[k]) for k in train.Bank._fields))
        for seed in seeds:
            for mode in spec["modes"]:
                pool = ordinary if mode == "smol_ordinary" else examples
                fn = partial(
                    train.train,
                    mode,
                    seed,
                    n,
                    pool,
                    fresh,
                    bank=bank,
                    steps=spec["steps"],
                    batch=spec["batch"],
                    horizons=spec["horizons"],
                    lr=spec["lr"],
                    alpha=spec["alpha"],
                    ent=spec["entropy"],
                )
                yield fn, [f"{mode}-{seed}"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("numerical", "text"))
    p.add_argument("directory", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", help="diagnostic subset of the prescribed seeds")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fresh = args.directory.resolve()
    ref = ORIGINAL / ("weights" if args.study == "numerical" else "text/weights")
    if fresh == ORIGINAL or ORIGINAL in fresh.parents:
        raise ValueError("refit into a scratch directory outside the published evidence")
    fresh.mkdir(exist_ok=True, parents=True)
    results = {}
    for run, names in jobs(args.study, fresh, args.seeds):
        if not args.check_only:
            run()
        for name in names:
            row = compare(ref, fresh, name)
            results[name] = row
            print(len(results), name, "training history and final tensors matched", flush=True)
    doc = dict(
        study=args.study,
        seeds=args.seeds or "all",
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        numpy=np.__version__,
        safetensors=safetensors.__version__,
        platform=platform.machine(),
        runs=results,
        code={
            f.name: digest(f)
            for f in (
                Path(__file__),
                HERE / "train.py",
                HERE / "smol.py",
                HERE / "kernels.cpp",
                HERE / "optimize.py",
                HERE / "run.json",
                HERE / "text_policy.py",
            )
        },
    )
    target = fresh / "receipt.json"
    if target.exists():
        if json.loads(target.read_text()) != doc:
            raise ValueError("incompatible receipt")
    elif not args.check_only:
        with target.open("x") as stream:
            json.dump(doc, stream, sort_keys=True, indent=2)
            stream.write("\n")
    print(
        f"{len(results)} models verified", sum(r["episodes"] for r in results.values()), "episodes"
    )


if __name__ == "__main__":
    main()
