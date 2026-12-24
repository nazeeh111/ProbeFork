"""Apply the frozen main selectors to the new hardware cases, without retraining."""

from __future__ import annotations

from collections import Counter
import gzip
from hashlib import sha256
import json
import time

import numpy as np
import torch

from experiments import lookahead, native
from experiments.evaluate import learned, load_agents, replay
from experiments.merge import write_npz

from .devices import DESIGNS, HERE, require
from .systems import REGISTRATION, ROLES, save

MODELS = ("smol", "smol_standard", "smol_summary", "smol_ordinary", "grid")
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
WEIGHTS = HERE.parents[1] / "results" / "weights"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def source_check():
    ledger = json.loads((WEIGHTS.parent / "audit/provenance/ledger.json").read_text())
    require(sha(HERE / "PROTOCOL.md") == REGISTRATION, "changed study plan")
    for source, digest in ledger["sources"].items():
        require(sha(native.SOURCE.parent / source) == digest, f"changed main study code {source}")
    files = dict(protocol=REGISTRATION)
    for model in MODELS:
        for seed in SEEDS:
            key = f"weights/{model}-{seed}.safetensors"
            value = sha(WEIGHTS.parent / key)
            require(ledger["inputs"][key] == value, "changed trained model")
            files[key] = value
    return files


def controllers():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return [x for x in load_agents(WEIGHTS, MODELS, SEEDS) if not x[0].startswith("init:")]


def design(folder, name):
    with gzip.open(folder / f"{name}.jsonl.gz", "rt") as f:
        items = list(map(json.loads, f))
    return [(row, side) for row in items for side in ROLES[row["regime"]]]


def prepare(items):
    ids = np.asarray([r["id"] + "/" + side for r, side in items])
    cols = np.asarray([r["columns"][side] for r, side in items], np.uint32)
    return ids, cols


def plan(folder, name, budget, agents):
    """One decision per reachable state. Stable, documented graph batching."""
    ids, cols = prepare(design(folder, name))
    tic = time.process_time()
    data = lookahead.evaluate(16, cols, budget, agents, chunk=64)
    q, cost, fixed, static = native.oracle(16, cols, budget, fixed=True)
    require(
        np.array_equal(q, data["q"]) and np.array_equal(cost, data["cost"]),
        "inconsistent reference plans",
    )
    more = np.stack([native.actions(16, cols, budget, m, static) for m in ("fixed", "oracle")])
    lives = []
    for path, expected in zip(more, (fixed, q[:, 0]), strict=True):
        live, cell, _ = replay(16, cols, path)
        require(np.array_equal(cell, data["cell"]), "wrong class definition")
        require(np.array_equal((live == cell).sum(1), expected), "optimum not attained")
        lives.append(live)
    require(np.array_equal((more[1] >= 0).sum((1, 2)), cost[:, 0]), "wrong adaptive cost")
    target = folder / f"{name}-{budget}.npz"
    write_npz(
        target,
        ids=ids,
        columns=cols,
        q=q,
        cost=cost,
        fixed=fixed,
        subset=static,
        names=np.concatenate((data["names"], ["fixed", "oracle"])),
        traces=np.concatenate((data["traces"], more)),
        nodes=data["nodes"],
        live=np.concatenate((data["live"], lives)),
        cell=data["cell"],
    )
    print(
        name,
        budget,
        len(ids),
        "menus",
        (len(data["names"]) + 2) * len(ids) * 16,
        "trajectories",
        round(time.process_time() - tic, 3),
        "CPU seconds",
        flush=True,
    )


def alternate_layout(folder, name, budget, agents):
    """Compare the trained actions to separate reachable-node batching."""
    from experiments.merge import load

    data = load(folder / f"{name}-{budget}.npz")
    ids, cols = prepare(design(folder, name))
    require(
        np.array_equal(data["columns"], cols) and np.array_equal(data["ids"], ids), "wrong cohort"
    )
    idx = {x: i for i, x in enumerate(data["names"])}
    counts = Counter()
    for model, agent, mode in agents:
        i = idx[model]
        path = learned(agent, mode, 16, cols, budget)
        live, cell, _ = replay(16, cols, path)
        won, ref = live == cell, data["live"][i] == cell
        counts.update(
            trajectories=live.size,
            paths=int((path != data["traces"][i]).any(2).sum()),
            outcomes=int((won != ref).sum()),
            delta=int(won.sum()) - int(ref.sum()),
            count_changes=int((won.sum(1) != ref.sum(1)).sum()),
            root_changes=int((path[:, 0, 0] != data["traces"][i, :, 0, 0]).sum()),
        )
    return dict(counts)


def run(folder, *, layout=False):
    record = source_check()
    agents = controllers()
    require(len(agents) == 72, "wrong number of policies")
    for name in DESIGNS:
        for budget in (3, 4):
            if layout:
                values = alternate_layout(folder, name, budget, agents)
                print(name, budget, values, flush=True)
                record[f"{name}-{budget}"] = values
            else:
                plan(folder, name, budget, agents)
    save(folder / ("batching.json" if layout else "checkpoints.json"), record)
