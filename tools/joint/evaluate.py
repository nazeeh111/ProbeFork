"""Deploy actual joint policies and verify each distinct submitted claim.

Evidence is indexed by method, system, arm, budget and truth. Because a
greedy policy is a deterministic function of its observations, each reachable
history occurs in exactly one node per evaluation tree.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from probefork import Observation, Report, Table, verify

from .portable import JointPolicy, deployment
from .study import (
    BUDGETS,
    DEPLOY,
    EVALUATE,
    SEEDS,
    STEPS,
    TRAIN,
    archive,
    digest,
    emit,
    json_text,
    panels,
    require,
)


def checkpoint(folder, seed, mode, *, steps=STEPS):
    path = folder / f"{mode}-{seed}.json"
    model = json.loads(path.read_text())
    cfg = model["config"]
    require(
        (cfg["seed"], cfg["mode"], cfg["steps"]) == (seed, mode, steps), "wrong checkpoint identity"
    )
    require(model["archive"] == digest(path.with_suffix(".npz")), "corrupt trace")
    require(model["progress"][-1]["parameters"] == model["weights"], "inconsistent parameters")
    return model


def actors(folder, seed, *, pilot=False):
    checkpoints = {
        mode: checkpoint(folder / "training", seed, mode, steps=8 if pilot else STEPS)
        for mode in TRAIN
    }
    models = {name: deployment(m["weights"]) for name, m in checkpoints.items()}
    models.update(blind=models["count"], initial=deployment(checkpoints["count"]["initial"]))
    emit(folder / "deploy" / f"{seed}.json", json_text(models))
    return {k: JointPolicy(models[k], blind=(k == "blind")) for k in DEPLOY}


def traverse(table, agent, horizon):
    # No data associated with a particular truth enters any call to agent.
    records = [None] * table.n

    def visit(history, reachable, remaining):
        move = agent(Observation(table, history, remaining))
        if remaining:
            require(
                type(move) is int and 0 <= move < table.m and move not in {j for j, _ in history},
                "illegal query or early stop",
            )
            for bit in (0, 1):
                subset = tuple(i for i in reachable if table.read(i, move) == bit)
                if subset:
                    visit((*history, (move, bit)), subset, remaining - 1)
            return
        require(type(move) is Report, "missing evidence report")
        valid = verify(table, history, move, budget=horizon)
        require(table.survivors(history) == sum(1 << r for r in reachable), "unfaithful trajectory")
        reward = int(move.verdict != "unresolved") if valid else -1
        if move.verdict == "unresolved":
            code = move.separator + 2
        else:
            code = ("identified", "ambiguous").index(move.verdict)
        mask = sum(1 << i for i in move.candidates)
        route = [q + 128 * v for q, v in history] + [255] * (4 - horizon)
        for r in reachable:
            require(records[r] is None, "same truth followed two policies")
            records[r] = (route, mask, code, reward)

    visit((), tuple(range(table.n)), horizon)
    require(all(records), "missing truth")
    return records


def panel_archives(agents, n, systems):
    shape = (len(agents), len(systems), 2, 2, n)
    data = dict(
        purchase=np.full((*shape, 4), 255, np.uint8),
        masks=np.zeros(shape, np.uint32),
        claims=np.zeros(shape, np.uint8),
        reward=np.zeros(shape, np.int8),
    )
    for sysid, pair in enumerate(systems):
        for arm, columns in enumerate(pair):
            table = Table(n, tuple(map(int, columns)))
            for b, h in enumerate(BUDGETS):
                for a, policy in enumerate(agents.values()):
                    trials = traverse(table, policy, h)
                    for field, values in zip(data.values(), zip(*trials, strict=True), strict=True):
                        field[a, sysid, arm, b] = values
    data["names"] = np.array(list(agents))
    return data


def run(folder: Path, *, pilot=False, seeds=SEEDS):
    data = {name: panels(name) for name in (("matched",) if pilot else EVALUATE)}
    for seed in (107,) if pilot else seeds:
        policies = actors(folder, seed, pilot=pilot)
        for name, (n, systems) in data.items():
            if pilot:
                systems = systems[:8]
            raw = panel_archives(policies, n, systems)
            file = folder / "evaluation" / f"{name}-{seed}.npz"
            archive(file, seed=np.array(seed, np.int64), **raw)
            print(name, seed, raw["reward"].size, "trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    parser.add_argument("--pilot", action="store_true")
    cli = parser.parse_args()
    run(cli.folder, pilot=cli.pilot, seeds=cli.seeds)
