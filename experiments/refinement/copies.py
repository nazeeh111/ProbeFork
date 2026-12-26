"""Replay the unchanged aperture game under pure replication of setting labels."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.merge import write_npz
from experiments.unknown.analyze import csv_content, save
from probefork import Table, UnknownEpisode, UnknownOracle
from .tree import STUDY, build, greedy, require, roster, utilities

COPIES = (1, 2, 4, 16)


def original(path, labels):
    with np.load(path, allow_pickle=False) as f:
        available = f["roster"].tolist()
        ids = [available.index(label) for label in labels]
        trace = {key: f[key][ids].transpose(1, 0, 2)
                 for key in ("live", "spent", "actions", "specimen")}
        require(f["columns"].shape == (640, 2, 7), "aperture catalog")
        return f["ids"], f["columns"], f["priority"], f["forced"], trace


def bind_priority(ties, grid, order):
    """Breadth-first action numbers with absent branches set to -1."""
    n, models = ties[0].shape
    winner = np.full((n, 128), -1, np.int8)
    for j in order.T[::-1]:
        take = (np.arange(128)[None, :] >> j[:, None]) & 1
        winner = np.where(take, j[:, None], winner)
    compiled = np.full((n, models, 7), -1, np.int8)
    batch = np.arange(n)[:, None]
    policies = np.arange(models)
    active = [(0, np.broadcast_to(batch, (n, models)))]
    for d, mask in enumerate(ties):
        following = []
        for slot, node in active:
            j = np.where(node < 0, -1, winner[batch, mask[node, policies]])
            compiled[:, :, slot] = j
            if d < 2:
                links = grid[d].children[node, j.clip(min=0)]
                for bit in (0, 1):
                    destination = np.where(j < 0, -1, links[:, :, bit])
                    following.append((2*slot+1+bit, destination))
        active = following
    return compiled


def sign_table(models, d):
    lookup = np.zeros((len(models), 33, 17), dtype=bool)
    for i, model in enumerate(models.values()):
        rule = model.sign
        for n in range(1, 17):
            for s in range(n, 2*n+1):
                lookup[i, s, n] = rule.predicts(d*s, d*s-n)
    return lookup


def execute(actions, columns, models, d):
    n, p = actions.shape[:2]
    worlds = np.arange(32)
    group = np.arange(n)[:, None]
    ended = np.zeros((n, p, 32), dtype=np.uint32)
    cost = np.zeros_like(ended, dtype=np.uint8)
    code = np.zeros_like(ended, dtype=np.int16)

    def step(states, depth, slot, path):
        if depth == 3:
            stop = states
        else:
            j = actions[:, :, slot]
            on = j >= 0
            stop = np.where(on, 0, states)
            rest = np.where(on, states, 0)
            one = rest & columns[group, j.clip(min=0)]
            require(np.all((~on) | ((one != 0) & (one != rest))), "invalid split")
            following = path | ((j.astype(np.int16)+1) << (3*depth))
            step(rest ^ one, depth+1, 2*slot+1, following)
            step(one, depth+1, 2*slot+2, following)
        terminal = ((stop[:, :, None] >> worlds) & 1).astype(bool)
        np.copyto(ended, stop[:, :, None], where=terminal, casting="unsafe")
        np.copyto(cost, depth, where=terminal)
        np.copyto(code, np.broadcast_to(path, (n, p))[:, :, None], where=terminal)

    step(np.full((n, p), (1 << 32)-1, dtype=np.int64), 0, 0, 0)
    require(np.all((ended >> worlds) & 1), "lost world")
    names = np.bitwise_count((ended & 65535) | (ended >> 16))
    sign = sign_table(models, d)[np.arange(p)[None, :, None], np.bitwise_count(ended), names]
    return dict(actions=actions, live=ended, spent=cost, specimen=names == 1, record=code,
                positive=sign)


def calibrations(data, d):
    """Verify equal multiplicities and recover the original ordered public tables."""
    groups = []
    for pair in data:
        menus = tuple(Table(16, tuple(map(int, arm))) for arm in pair)
        expanded = menus*d
        frequencies = Counter(expanded)
        canonical = tuple(frequencies)
        require(len(canonical) == 2 and canonical == menus
                and set(frequencies.values()) == {d}, "unequal calibration copies")
        groups.append(expanded)
    return groups


def crosscheck(data, models, d, priority, baseline, replay):
    expanded = calibrations(data, d)
    selected = set()
    for condition in (replay["specimen"] != baseline["specimen"],
                      replay["record"] != baseline["record"],
                      ~replay["specimen"], replay["positive"] != replay["specimen"]):
        hits = np.flatnonzero(condition)
        if len(hits):
            selected.add(tuple(map(int, np.unravel_index(hits[0], condition.shape))))
    for i, name in enumerate(("hand", "plan-26001", "sample-26024")):
        selected.add((i, list(models).index(name), i))
    for i, index, world in sorted(selected):
        model = list(models.values())[index]
        table = expanded[i]
        flat = tuple(dict.fromkeys(table))
        for panels, target in ((table, replay), (flat, baseline)):
            setting = world//16+len(panels)-2
            trial = UnknownEpisode(panels, setting, world % 16, 3, target="specimen")
            obs = trial.observe()
            planner = model.planner(obs, priority=priority[i].tolist())
            slot = 0
            while obs.remaining:
                j = planner.choose(obs.remaining, obs.live)
                require((-1 if j is None else j) == target["actions"][i, index, slot],
                        "portable decision", d, i, index, world)
                if j is None:
                    break
                obs = trial.measure(j)
                slot = 2*slot+1+obs.history[-1][1]
            result = trial.submit(obs.prove())
            require(result.valid and result.reward == target["specimen"][i, index, world]
                    and result.spent == target["spent"][i, index, world], "portable outcome")
        if i == 0:
            base = UnknownOracle(flat, target="specimen").value(3)
            copy = UnknownOracle(table, target="specimen").value(3)
            require(copy.solved == d*base.solved and copy.neg_cost == d*base.neg_cost,
                    "value changed")
    return sorted(selected)


def metrics(baseline, replay):
    paid, old = replay["specimen"], baseline["specimen"]
    positive = replay["positive"]
    roots = replay["actions"][:, :, 0]
    data = dict(wins=paid, purchases=replay["spent"], gained=paid & ~old, lost=old & ~paid,
                changed=replay["record"] != baseline["record"], false_positive=positive & ~paid,
                false_negative=(~positive) & paid)
    result = {key: field.reshape(320, 2, paid.shape[1], 32).sum((1, 3))
              for key, field in data.items()}
    result["switched"] = (roots[::2] != roots[1::2]).astype(np.int8)
    result["first_changed"] = (roots != baseline["actions"][:, :, 0]).reshape(
        320, 2, paid.shape[1]).sum(1)
    return result


def intervals(draws, seed):
    rng = np.random.default_rng(seed)
    for n in (24, 320):
        idx = rng.integers(0, n, (draws, n))
        counts = np.zeros((draws, n), np.float64)
        np.add.at(counts, (np.arange(draws)[:, None], idx), 1)
        yield counts


def run(folder, source, check=False):
    models = utilities(("plan", "sample"))
    labels = list(models)
    ids, paired, order, forced, gold = original(source, labels)
    columns = paired[:, 0, :] | (paired[:, 1, :] << 16)
    cells = build(columns.tolist(), 16, 3)
    seed_draws, design_draws = intervals(20000, 261280)
    summary, rows, checks = [], [], {}
    for d in COPIES:
        choices = greedy(cells, roster(models), 3, copies=d)
        selected = bind_priority(choices, cells, order)
        trace = execute(selected, columns, models, d)
        if d == 1:
            for key, value in gold.items():
                require(np.array_equal(trace[key], value), "original mismatch", key)
            baseline = trace
        checks[d] = crosscheck(paired, models, d, order, baseline, trace)
        counts = metrics(baseline, trace)
        if d == 1:
            old = counts["wins"]
        diff = counts["wins"]-old
        require(np.array_equal(diff, counts["gained"]-counts["lost"]), "difference")
        for j, name in enumerate(labels):
            method, _, seed = name.partition("-")
            rows.append(dict(copies=d, policy=method, seed=seed,
                             certified=models[name].sign.counterexample(2*d) is None,
                             trials=20480, **{key: int(v[:, j].sum()) for key, v in counts.items()}))
        for method in ("hand", "plan", "sample"):
            indices = [j for j, key in enumerate(labels) if key.partition("-")[0] == method]
            trials = len(indices)*20480
            change = diff[:, indices].T
            if method != "hand" and d > 1:
                draws = ((seed_draws @ change)*design_draws).sum(1)/trials
                lo, hi = np.quantile(draws, [.025, .975], method="linear")
            else:
                lo, hi = ("", "") if method == "hand" else (0., 0.)
            entry = dict(copies=d, policy=method, trials=trials,
                         certified=sum(models[labels[i]].sign.counterexample(2*d) is None
                                       for i in indices),
                         **{k: int(v[:, indices].sum()) for k, v in counts.items()},
                         rate=float(counts["wins"][:, indices].sum()/trials),
                         difference=float(change.sum()/trials), low=lo, high=hi)
            summary.append(entry)
            print(entry, flush=True)
        path = folder/f"labels-{d}.npz"
        require(not check or path.exists(), "missing replay", d)
        write_npz(path, roster=np.array(labels), ids=ids, actions=selected, live=trace["live"],
                  spent=trace["spent"], positive=trace["positive"], **counts)
    save(folder/"copies.csv", csv_content(summary), check)
    save(folder/"copies-seeds.csv", csv_content(rows), check)
    info = dict(source=sha256(source.read_bytes()).hexdigest(), nodes=[len(g.mass) for g in cells],
                reference=dict(optimum=int(forced.max(2).sum()),
                               shared=int(forced.sum(1).max(1).sum())), probes=checks)
    save(folder/"checks.json", (json.dumps(info, indent=2, sort_keys=True)+"\n").encode(), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", type=Path, default=STUDY/"deployment/aperture.npz")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.source, args.check)
