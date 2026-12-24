"""Evaluate all archived numerical selectors under every public tie order."""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import subprocess
import sys
from functools import cache
from hashlib import sha256
from math import factorial
from pathlib import Path

import numpy as np

from experiments.merge import load, write_npz

from .graphs import (
    HERE,
    POPULATION,
    RESULTS,
    ROOT,
    SIZES,
    assemble,
    digest,
    parity,
    plan,
    require,
)

SOURCE = HERE / "engine.cpp"
LIB = ROOT / "work/native/namedsix.so"
MAIN = json.loads((ROOT / "experiments/run.json").read_bytes())


def build():
    LIB.parent.mkdir(parents=True, exist_ok=True)
    out = LIB.with_suffix(f".{os.getpid()}.so")
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            str(SOURCE),
            "-o",
            str(out),
        ],
        check=True,
    )
    out.replace(LIB)


@cache
def library():
    require(
        LIB.is_file() and LIB.stat().st_mtime_ns >= SOURCE.stat().st_mtime_ns,
        "run python -m experiments.namedsix.evaluate --build",
    )
    fn = C.CDLL(str(LIB)).evaluate
    fn.argtypes = [C.c_int] * 4 + [C.c_void_p] * 4
    fn.restype = C.c_int
    return fn


def engine(nodes, live, ties, roots):
    rows = len(nodes)
    require(
        nodes.ndim == 2
        and nodes.dtype == np.int32
        and nodes.shape[1] in (19, 22)
        and live.dtype == np.uint64
        and live.shape == (rows,)
        and ties.ndim == 2
        and ties.dtype == np.uint8
        and ties.shape[1] == rows
        and type(roots) is int
        and 0 < roots < rows,
        "graph shape",
    )
    m = (nodes.shape[1] - 1) // 3
    nodes, live, ties = map(np.ascontiguousarray, (nodes, live, ties))
    out = np.empty((len(ties), roots, factorial(m), 6), np.uint8)
    rc = library()(m, rows, roots, len(ties), *(x.ctypes.data for x in (nodes, live, ties, out)))
    require(rc == 0, f"invalid graph or decisions ({rc})")
    return out


def masks(graph, scores):
    balances = graph["nodes"][:, 1::3]
    valid = balances > 0
    codes = graph["features"]
    require(np.array_equal(codes >= 0, np.stack([valid, valid])), "invalid feature index")
    bits = (1 << np.arange(balances.shape[1])).astype(np.uint8)

    def ties(values):
        best = np.where(valid, values, -np.inf).max(1, keepdims=True)
        return ((values == best) & valid).astype(np.uint8) @ bits

    result = [ties(balances), ties(64 * graph["last"] + balances)]
    for name, logit in zip(scores["names"], scores["logits"], strict=True):
        limited = name.split(":")[0] in ("smol_summary", "strict_restricted")
        result.append(ties(logit[codes[int(limited)]]))
    return np.stack(result)


def weights(path):
    """Bind the fitted parameters to their original optimization identities."""
    from experiments.curriculum import load_bank
    from experiments.evaluate import load_agents
    from experiments.partners import checked_run
    from experiments.strict import data, train
    from experiments.train import scoring

    payload = {}
    reports = json.loads((RESULTS / "refits/main.json").read_bytes())["main"]["weights"]
    for s in MAIN["seeds"]:
        for method in MAIN["modes"]:
            key = f"{method}-{s}"
            file = RESULTS / "weights" / (key + ".safetensors")
            require(key in reports and file.is_file(), "missing main refit")
            payload[key] = digest(file)
            require(payload[key] == reports[key]["original"], "changed fitted weights")
    agents = [
        (tag, policy)
        for tag, policy, _ in load_agents(RESULTS / "weights", MAIN["modes"], MAIN["seeds"])
    ]
    support = data.population()
    bank = load_bank(data.BANK)
    for seed in data.SEEDS:
        agents.append((f"strict_initial:{seed}", scoring("smol", seed, bank).eval()))
        for mode in data.MODES:
            address = path / "weights" / f"{mode}-{seed}"
            cfg = train.configuration(seed, mode, 384, support)
            policy, history, _ = checked_run(address, cfg)
            payload[f"strict_{mode}-{seed}"] = history[-1]["weights"]
            agents.append((f"strict_{mode}:{seed}", policy.eval()))
    require(
        len(payload) == 180 and len({s for s, _ in agents}) == len(agents) == 216, "wrong roster"
    )
    return agents, payload


def calculate(graph, scores):
    ties = masks(graph, scores)
    events = engine(graph["nodes"], graph["live"], ties, len(graph["q"]))
    names = np.asarray(["entropy", "last", *scores["names"]])
    return dict(**graph, ties=ties, events=events, names=names)


def typed(values):
    h = sha256()
    for k, a in sorted(values.items()):
        h.update(repr((k, a.dtype.str, a.shape)).encode("ascii"))
        h.update(np.ascontiguousarray(a).data)
    return h.hexdigest()


def save(file, data, check, receipts):
    require(not check or file.is_file(), f"missing {file.name}")
    write_npz(file, **data)
    receipts[file.name] = typed(data)


def run(dest, *, check=False, cached=None, strict=RESULTS / "strict"):
    import torch

    from experiments.strict.evaluate import logits

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs = [
        SOURCE,
        HERE / "graphs.py",
        HERE / "evaluate.py",
        ROOT / "probefork/selector.py",
        ROOT / "experiments/train.py",
        ROOT / "experiments/smol.py",
        ROOT / "experiments/evaluate.py",
        ROOT / "experiments/strict/evaluate.py",
        ROOT / "experiments/run.json",
        ROOT / "tools/sixcheck/seven.json",
    ]
    meta = {
        "protocol": plan(),
        "population": digest(POPULATION),
        "reference_actions": parity(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "sources": {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
    }
    require(not check or cached is None, "full verification must recompute features")
    if cached is not None:
        source = json.loads((cached / "graphs.json").read_bytes())
        require(
            all(source[k] == meta[k] for k in ["population", "protocol", "reference_actions"]),
            "cached input mismatch",
        )
    agents, meta["weights"] = weights(strict)
    print("Loaded", len(agents), "trained and untrained policies", flush=True)
    for section, sizes in SIZES.items():
        receipts = meta[section] = {}
        if cached is None:
            bank, graphs = assemble(section)
        else:
            bank = load(cached / section / "bank.npz")["bank"]
            graphs = {n: load(cached / section / f"rows{n}.npz") for n in sizes}
        scores = logits(agents, bank)
        save(dest / section / "logits.npz", scores, check, receipts)
        for n in sizes:
            out = calculate(graphs[n], scores)
            save(dest / section / f"rows{n}.npz", out, check, receipts)
            print(n, "cases", out["events"].shape, "verified", flush=True)
            del out
    text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    path = dest / "evaluation.json"
    if check or path.exists():
        require(json.loads(path.read_text()) == meta, "evaluation receipt changed")
    else:
        with path.open("x") as f:
            f.write(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", nargs="?", type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--cached", type=Path, help="prepared scratch graph directory, omitted on verification"
    )
    p.add_argument("--strict", type=Path, default=RESULTS / "strict")
    args = p.parse_args()
    if args.build:
        build()
    if args.dest is not None:
        run(args.dest, check=args.check, cached=args.cached, strict=args.strict)
    elif not args.build:
        p.error("supply an output directory or --build")
