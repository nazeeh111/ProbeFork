"""Exhaustive row replay for the incidence study.

All action indices refer to the priority-permuted test order. Predictions
and the permutation mapping those indices to original tests are retained.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .. import native
from ..evaluate import replay
from ..merge import write_npz
from .data import exclusions, panels
from .policy import N, Inputs, statistics
from .rules import (
    ARMS, BUDGETS, CLASSICAL, COHORTS, PROTOCOL, SEEDS, TRIAL, digest, require,
)
from .training_audit import checkpoints


def scores(agent, inputs):
    """One million integer units per logit. Retain ties for the common priority."""
    values = agent(Inputs(*[x.double() for x in inputs[:3]], inputs.legal)).numpy()
    require(np.isfinite(values).all() and (np.abs(values) <= 1e9).all(), "invalid score")
    return np.rint(values * 1_000_000).astype(np.int64)


@torch.inference_mode()
def block(agents, columns, budget):
    """Build trees jointly, sharing only the public count calculation.

    The state identifier combines the system index with a 16-bit live set.
    All compatible truths visit the same state and receive one decision.
    """
    m = columns.shape[1]
    systems, models = len(columns), len(agents)
    full = (1 << N) - 1
    live = np.full((models, systems, N), full, dtype=np.uint32)
    traces = np.empty((*live.shape, budget), np.int8)
    starts = np.empty((models, systems, m), np.int64)
    sys = np.arange(systems, dtype=np.uint32)[None, :, None]
    shifts = np.arange(N, dtype=np.uint32)[None, None]
    for step in range(budget):
        key = (sys << N) | live
        unique, inverse = np.unique(key, return_inverse=True)
        inverse = inverse.reshape(key.shape)
        where = unique >> N
        masks = unique & full
        tensors = statistics(columns[where], masks, budget - step)
        moves = traces[..., step]
        for j, (name, agent) in enumerate(agents.items()):
            idx, which = np.unique(inverse[j], return_inverse=True)
            index = torch.from_numpy(idx)
            visible = Inputs(*[v.index_select(0, index) for v in tensors])
            logits = scores(agent, visible)
            require(logits.shape == (len(idx), m), "logit shape " + name)
            if step == 0:
                require(len(idx) == systems, "initial states")
                starts[j] = logits
            choice = logits.argmax(1).astype(np.int8)
            choice[~visible.legal.any(1).numpy()] = -1
            moves[j] = choice[which.reshape(systems, N)]
        col = columns[sys, np.maximum(moves, 0)]
        observed = (col >> shifts) & 1
        live &= np.where(moves == -1, full, np.where(observed, col, full ^ col)).astype(np.uint32)
    return traces, live, starts


def learned(agents, columns, budget, block_size=128):
    batches = [
        block(agents, columns[j:j + block_size], budget)
        for j in range(0, len(columns), block_size)
    ]
    return tuple(np.concatenate(chunks, axis=1) for chunks in zip(*batches, strict=True))


def compare(agents, columns, budget):
    """Run direct and classical rules on the same ordered menus."""
    names = tuple(agents) + CLASSICAL
    q, costs, fixed, subset = native.oracle(N, columns, budget, fixed=True)
    rules = [native.actions(N, columns, budget, m, subset) for m in CLASSICAL]
    actions, leaves, logits = learned(agents, columns, budget)
    tests = np.concatenate([actions, np.stack(rules)])
    finals, counts = [], []
    for j, name in enumerate(names):
        end, cell, cost = replay(N, columns, tests[j])
        won = (end == cell).sum(1)
        require(np.all(won <= q[:, 0]), "exceeded optimal certification")
        if name == "oracle":
            require(np.array_equal(won, q[:, 0]), "adaptive optimum")
            require(np.array_equal(cost.sum(1), costs[:, 0]), "optimal cost")
        elif name == "fixed":
            require(np.array_equal(won, fixed), "fixed optimum")
        else:
            require(np.all((end == cell) | (cost == budget)), "premature stop " + name)
        if name in agents:
            require(np.array_equal(end, leaves[j]), "live sets disagree")
            require(
                np.array_equal(logits[j].argmax(1), tests[j, :, 0, 0]),
                "opening differs from the recorded score",
            )
        finals.append(end)
        counts.append(cost)
    return dict(
        names=np.array(names), tests=tests, live=np.stack(finals), spent=np.stack(counts),
        cell=cell, q=q, costs=costs, fixed=fixed, subset=subset, root=logits,
    )


def matches(agents, columns, budget):
    """Check the pooled information boundary before comparing policies."""
    full = np.full(len(columns), (1 << N) - 1, np.uint32)
    left, right = [statistics(columns[:, i], full, budget) for i in (0, 1)]
    for field in ("sizes", "mean", "legal"):
        require(torch.equal(getattr(left, field), getattr(right, field)), "pooled input " + field)
    different = (left.moment != right.moment).flatten(start_dim=1).any(1).numpy()
    arms = [compare(agents, columns[:, j], budget) for j in range(2)]
    for i, name in enumerate(agents):
        diff = (arms[0]["root"][i] != arms[1]["root"][i]).any(1)
        require(not np.any(diff & ~different), "changed deterministic score on identical inputs")
        if name.startswith("pooled:"):
            require(not diff.any(), "arm information in the pooled control")
    return arms, different


def pilot():
    """Small data from the training set only, excluded from the final results."""
    from ..train import read_pairs
    from .rules import PAIRS

    _, pairs = read_pairs(PAIRS)
    cols = pairs[:8]
    perm = np.stack([np.arange(7)] * len(cols))
    return [("training", dict(
        ids=np.array([str(j) for j in range(len(cols))]),
        columns=cols,
        original=cols.copy(),
        slot=(cols[:, 0] != cols[:, 1]).argmax(1),
        perm=perm,
    ))]


def run(folder, *, smoke=False, check=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = checkpoints(folder, smoke=smoke, check=check)
    record = dict(
        protocol=PROTOCOL,
        seeds=TRIAL if smoke else SEEDS,
        training=digest(folder / "tables/training.csv"),
        exclusions={} if smoke else {f"{p.parent.name}/{p.name}": digest(p) for p in exclusions()},
        data={}, results={},
    )
    path = folder / "deploy"
    for cohort, meta in (pilot() if smoke else panels(folder)):
        if not smoke:
            record["data"][cohort] = digest(folder / "data" / f"{cohort}.jsonl.gz")
        for b in BUDGETS:
            arms, distinct = matches(models, meta["columns"], b)
            name = f"{cohort}-{b}.npz"
            file = path / name
            require(not check or file.exists(), "missing deployment " + name)
            require(
                np.array_equal(arms[0]["names"], arms[1]["names"]),
                "mismatched treatment order",
            )
            fields = {k: np.stack([arm[k] for arm in arms]) for k in arms[0] if k != "names"}
            write_npz(
                file, names=arms[0]["names"], arms=np.array(ARMS), distinct=distinct,
                **meta, **fields,
            )
            record["results"][name] = digest(file)
            print(name, "arm, policy, system, truth, step", fields["tests"].shape, flush=True)
    require(smoke or list(record["data"]) == list(COHORTS), "missing cohort")
    require(
        {f.name for f in path.iterdir()} == set(record["results"]),
        "unexpected files in deployment",
    )
    result = json.dumps(record, sort_keys=True, indent=2) + "\n"
    file = folder / "evaluation.json"
    if file.exists() or check:
        require(file.read_text("utf8") == result, "evaluation record changed")
    else:
        with file.open("x", encoding="utf8") as output:
            output.write(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, smoke=args.smoke, check=args.check)
