"""Deploy fixed schedules on fresh mechanisms and preserve the complete decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .. import catalog, lookahead, native
from ..evaluate import load_agents, replay
from ..merge import write_npz
from ..strict.evaluate import logits
from .rules import (
    ARMS,
    BUDGETS,
    CLASSICAL,
    COHORTS,
    HERE,
    LEARNED,
    N,
    RESULTS,
    SEEDS,
    digest,
    names_for_scores,
    path_names,
    policies,
    require,
    save_text,
    stages_for,
)


def checkpoints(seeds=SEEDS):
    """Identify all three trained checkpoints and rebuild the original initialization."""
    records = json.loads((RESULTS / "refits" / "main.json").read_text())["main"]["weights"]
    modes = tuple(x for x in LEARNED.values() if x != "smol_init")
    weights = RESULTS / "weights"
    files = {}
    for seed in seeds:
        for mode in modes:
            key = f"{mode}-{seed}"
            path = weights / f"{key}.safetensors"
            files[path.name] = digest(path)
            require(files[path.name] == records[key]["original"], f"wrong weights {key}")
    agents = [
        (name, actor)
        for name, actor, _ in load_agents(weights, modes, seeds)
        if not name.startswith("init:")
    ]
    require(tuple(x for x, _ in agents) == names_for_scores(seeds), "model order")
    return agents, files


def features(cols, layers):
    """Index every legal action on every reachable live set, including off-policy ones."""
    blocks = []
    for layer in layers[:-1]:
        x, mask = native.inputs(N, cols[layer.owner], layer.h, layer.live)
        require(np.array_equal(mask, layer.mask) and np.isfinite(x[mask]).all(), "inputs")
        words = np.ascontiguousarray(x[mask], dtype="<f4").view("V136").ravel()
        unique, index = np.unique(words, return_inverse=True)
        layer.index = index.ravel()
        blocks.append(unique)
    keys = np.unique(np.concatenate(blocks))
    require(len(keys), "no informative measurements")
    for layer, block in zip(layers[:-1], blocks, strict=True):
        layer.index = np.searchsorted(keys, block)[layer.index]
    return keys.view("<f4").reshape(-1, 34)


def act(layer, matrix):
    """Avoid a dense history by policy by test tensor."""
    require(np.isfinite(matrix).all(), "nonfinite scores")
    out = np.empty((len(matrix), len(layer.live)), dtype=np.int8)
    values = np.full(layer.mask.shape, -np.inf, dtype=np.float32)
    for dst, scores in zip(out, matrix, strict=True):
        values[layer.mask] = scores[layer.index]
        dst[:] = np.where(layer.open, values.argmax(1), -1)
    return out


def schedules(cols, budget, agents, seeds):
    """Construct selectors before computing any reference trajectories or optimal labels."""
    layers = lookahead.graph(N, cols, budget)
    bank = features(cols, layers)
    scores = logits(agents, bank)
    id_of = {name: k for k, name in enumerate(scores["names"])}
    require(tuple(id_of) == names_for_scores(seeds), "score order")
    names = policies(seeds)
    stages = np.array(stages_for(names, budget))
    future = None
    for t in reversed(range(budget)):
        layer, child = layers[t : t + 2]
        choices = act(layer, scores["logits"])
        balance = child.mass[layer.next].min(2)
        classical = {"E": lookahead.best(balance, layer)}
        if layer.h == 1:
            gain = child.terminal[layer.next].sum(2)
            classical["X"] = lookahead.best(32 * gain + balance, layer)
            future = np.where(layer.open, np.where(layer.mask, gain, 0).max(1), layer.terminal)
        if layer.h == 2:
            # Keep single classes. Otherwise take the best one-test count in each child.
            gain = future[layer.next].sum(2)
            classical["D"] = lookahead.best(32 * gain + balance, layer)
        rows = []
        for name, code in zip(names, stages[:, t], strict=True):
            if code == "-":
                continue
            if code in classical:
                rows.append(classical[code])
            else:
                rows.append(choices[id_of[LEARNED[code] + ":" + name.split(":")[1]]])
        layer.action = np.stack(rows)
    paths = lookahead.traverse(N, cols, layers, "action")
    states = np.array([layer.open.sum() for layer in layers[:-1]])
    return names, stages, paths, states, scores


def check_prefixes(names, stages, traces):
    """All schedules with a common sequence of decisions share that trajectory prefix."""
    seen = {}
    for name, stage, trace in zip(names, stages, traces, strict=True):
        if stage[0] == "-":
            continue
        seed = name.partition(":")[2]
        prefix = ()
        for t, code in enumerate(stage):
            prefix += ((code, seed if code in LEARNED else ""),)
            current = trace[..., t]
            require(np.array_equal(seen.setdefault(prefix, current), current), f"prefix {name}/{t}")


def verify_suffix(cols, budget, names, traces):
    """Check each exact suffix against the unrelated recursive solver on its own histories."""
    eed = traces[names.index("EED")]
    for name, trace in zip(names, traces, strict=True):
        code = name.partition(":")[0]
        if not code.endswith(("D", "X")):
            continue
        if budget == 3 and code == "ELD":
            require(np.array_equal(trace, eed), "ELD and EED differ with three purchases")
        h = 2 if code.endswith("D") else 1
        live = replay(N, cols, trace[..., :-h])[0]
        owners, rows = np.nonzero((live & (0 - live)) == (1 << np.arange(N)))
        values = native.oracle(N, cols[owners], h, live[owners, rows])[0]
        best = np.bincount(owners, weights=values[:, 0], minlength=len(cols))
        final, cell, _ = replay(N, cols, trace)
        require(np.array_equal((final == cell).sum(1), best), f"suboptimal suffix {name}")


def panel(rows, arm, budget, agents, seeds=SEEDS):
    cols = np.array([r["columns"][arm] for r in rows], np.uint32)
    require(cols.shape == (len(rows), 7) and all(r["n"] == N for r in rows), "menu dimensions")
    names, stages, paths, states, scores = schedules(cols, budget, agents, seeds)
    q, cost, fixed, subset = native.oracle(N, cols, budget, fixed=True)
    other = [native.actions(N, cols, budget, m, subset) for m in CLASSICAL]
    traces = np.concatenate([paths, np.stack(other)])
    require(np.array_equal(traces[0], native.actions(N, cols, budget, "entropy")), "entropy")
    check_prefixes(names, stages, traces)
    verify_suffix(cols, budget, names, traces)
    lives = []
    for name, trace in zip(names, traces, strict=True):
        live, cell, spent = replay(N, cols, trace)
        won = (live == cell).sum(1)
        require((won <= q[:, 0]).all(), "exceeded adaptive bound")
        if name == "oracle":
            require(
                np.array_equal(won, q[:, 0]) and np.array_equal(spent.sum(1), cost[:, 0]),
                "wrong adaptive optimum",
            )
        elif name == "fixed":
            require(np.array_equal(won, fixed), "wrong fixed optimum")
        else:
            require(np.all((live == cell) | (spent == budget)), "premature stop")
        lives.append(live)
    slot = np.array([r["family"]["slot"] for r in rows])
    never = np.full(len(cols), -1, np.int32)
    for j in np.unique(slot):
        take = slot == j
        never[take] = native.oracle(N, cols[take], budget, skip=int(j))[0][:, 0]
    data = dict(
        ids=np.array([r["id"] for r in rows]),
        columns=cols,
        q=q,
        cost=cost,
        fixed=fixed,
        subset=subset,
        slot=slot,
        never=never,
        cell=cell,
        names=np.array(names),
        traces=traces,
        live=np.stack(lives),
        stages=stages,
        states=states,
    )
    return data, scores


def run(folder, check=False):
    from ..provenance import arrays_digest

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if check:
        for key in ("scores", "paths"):
            require(
                {f.name for f in (folder / key).glob("*.npz")} == set(path_names()),
                f"incomplete {key} files",
            )
    agents, weights = checkpoints()
    prior = sorted((RESULTS / "datasets").glob("*.jsonl.gz"))
    require(len(prior) == 16, "expected original exclusions")
    record = dict(
        schema=1,
        seeds=SEEDS,
        checkpoints=weights,
        protocol=digest(HERE / "PROTOCOL.md"),
        cohorts=digest(HERE / "cohorts.json"),
        exclude={p.name: digest(p) for p in prior},
        data={},
        panels={},
    )
    for cohort, spec in COHORTS.items():
        source = folder / "data" / f"{cohort}.jsonl.gz"
        require(source.is_file(), "generate the fixed catalogs first")
        catalog.create(source.parent, cohort, spec, prior)
        prior.append(source)
        rows = list(catalog.records(source))
        for row in rows:
            catalog.verify_record(row)
        record["data"][source.name] = digest(source)
        for b in BUDGETS:
            for arm in ARMS:
                file = f"{cohort}-{b}-{arm}.npz"
                data, scores = panel(rows, arm, b, agents)
                for key, arrays in (("scores", scores), ("paths", data)):
                    write_npz(folder / key / file, **arrays)
                entry = dict(
                    paths=arrays_digest(data, sorted(data)),
                    scores=arrays_digest(scores, sorted(scores)),
                    histories=data["states"].tolist(),
                    vectors=len(scores["bank"]),
                    episodes=int(data["live"].size),
                )
                record["panels"][file] = entry
                print(file, entry, flush=True)
    save_text(
        folder / "evaluation.json", json.dumps(record, indent=2, sort_keys=True) + "\n", check
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)


if __name__ == "__main__":
    main()
