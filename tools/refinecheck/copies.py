"""Recompute the labels intervention by direct decisions and public transcripts."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .search import HERE, ROOT, Search, checksum, digest, require, roster

SOURCE = ROOT/"results/placement/data/aperture.jsonl.gz"
BASE = ROOT/"results/placement/deployment/aperture.npz"
COPIES = (1, 2, 4, 16)


def original(path, labels):
    with np.load(path, allow_pickle=False) as ref:
        order = ref["roster"].tolist()
        ids = [order.index(key) for key in labels]
        snapshots = {name: ref[name][ids] for name in ("actions", "live", "spent", "specimen")}
        snapshots.update({name: ref[name] for name in ("priority", "ids", "columns", "forced")})
    return snapshots


def canonical(block):
    """Each expanded row is a complete setting-by-specimen prediction vector."""
    x, y = block
    predictions = tuple(tuple(sum(((c >> i) & 1) << j for j, c in enumerate(side))
                              for i in range(16)) for side in (x, y))
    require(predictions[0] != predictions[1], "original duplicate")
    for d in COPIES:
        expanded = tuple(setting for setting in predictions for _ in range(d))
        counts = Counter(expanded)
        require(tuple(counts) == predictions and set(counts.values()) == {d}, "unequal weights")
        # Reconstruct both public tables solely from distinct prediction rows.
        recovered = tuple(tuple(sum(((value >> j) & 1) << i for i, value in enumerate(setting))
                                for j in range(7)) for setting in counts)
        require(recovered == block, "reconstruction")
    return tuple(a | (b << 16) for a, b in zip(x, y, strict=True))


def decisions(search, masks, priority):
    """Propagate all policies down both branches of the tree, independent of truth."""
    count = masks[0, 3].shape[1]
    lookup = np.full(128, -1, dtype=np.int8)
    for j in reversed(priority):
        lookup[(np.arange(128) & (1 << int(j))) != 0] = j
    trees = np.full((count, 7), -1, dtype=np.int8)
    winners = np.zeros((count, 7), dtype=np.uint8)
    state = np.zeros((count, 1), dtype=int)
    for d, level in enumerate(search.levels[:3]):
        offered = masks[d, 3-d][state, np.arange(count)[:, None]]
        offered[state < 0] = 0
        picked = lookup[offered]
        trees[:, 2**d-1:2**(d+1)-1] = picked
        winners[:, 2**d-1:2**(d+1)-1] = offered
        if d < 2:
            links = np.full((len(level.states), 8, 2), -1, dtype=int)
            for i, nodes in enumerate(level.links):
                for j, pair in nodes.items():
                    links[i, j] = pair
            state = links[state, picked].reshape(count, -1)
    return trees, winners


def replay(columns, trees):
    """Walk every one of the 32 physical worlds, retaining exact history codes."""
    col = np.array(columns, dtype=np.uint32)
    world = np.arange(32, dtype=np.uint32)[None, :]
    label = np.arange(len(trees))[:, None]
    live = np.full((len(trees), 32), 0xffffffff, dtype=np.uint32)
    node = np.zeros_like(live, dtype=int)
    spent = np.zeros_like(live, dtype=np.uint8)
    history = np.zeros_like(live, dtype=np.uint16)
    for d in range(3):
        action = trees[label, node]
        bit = (col[action] >> world) & 1
        match = np.where(bit == 1, col[action], ~col[action])
        buy = action >= 0
        require(((live & match) != live)[buy].all(), "unnecessary constant action")
        live[buy] &= match[buy]
        node = 2*node+1+bit
        spent += buy
        code = 2*action.astype(int)+bit+1
        history |= np.where(buy, code << (4*d), 0).astype(np.uint16)
    require(((live >> world) & 1).all(), "world omitted")
    return dict(actions=trees, live=live, spent=spent, history=history)


def run_population(models, source):
    labels = [m.label for m in models]
    baseline = original(source, labels)
    priorities = np.random.default_rng(260091)
    results, total = [], sha256()
    with gzip.open(SOURCE, "rt") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            want = priorities.permutation(7)
            require(baseline["ids"][i] == row["id"], "id")
            for offset, other in enumerate(("y", "z")):
                index = 2*i+offset
                priority = baseline["priority"][index]
                block = tuple(tuple(row["columns"][key]) for key in ("x", other))
                require(np.array_equal(want, priority), "priority")
                require(np.array_equal(block, baseline["columns"][index]), "input order")
                columns = canonical(block)
                graph = Search(16, columns, 3)
                require(np.array_equal([x[0] for x in graph.openings],
                                       baseline["forced"][i, offset]), "price")
                choices = graph.choices(models, COPIES, full_only=True)
                for a in choices.values():
                    total.update(a.tobytes())
                trees, winners = decisions(graph, choices, priority)
                result = replay(columns, trees)
                result["greedy"] = winners
                results.append(result)
            if (i+1) % 40 == 0:
                print("Checked", i+1, "pairs", flush=True)
    require(len(results) == 640, "inventory")
    # dimensions are copy factor, frozen policy, arrangement and node or world
    data = {k: np.stack([r[k] for r in results], axis=1).reshape(
        len(COPIES), len(models), 640, -1) for k in results[0]}
    mass = np.bitwise_count(data["live"])
    names = np.bitwise_count((data["live"] >> 16) | (data["live"] & 65535))
    data["specimen"] = names == 1
    for k in ("actions", "spent", "live", "specimen"):
        require(np.array_equal(data[k][0], baseline[k]), "original rollout", k)
    sign = np.zeros((len(COPIES), len(models), 33, 17), dtype=bool)
    for i, d in enumerate(COPIES):
        for index, m in enumerate(models):
            for size in range(1, 33):
                for n in range(1, min(size, 16)+1):
                    sign[i, index, size, n] = m.signed(d*size, n)
    data["positive"] = sign[np.arange(len(COPIES))[:, None, None, None],
                            np.arange(len(models))[None, :, None, None], mass, names]
    return data, total.hexdigest(), baseline["forced"]


def summarize(data, models, forced):
    """Produce raw totals, per-actor losses, subgroup bootstrap and sign mistakes."""
    winners = data["specimen"]
    positive = data["positive"]
    live = data["live"]
    heads = data["actions"][..., 0].astype(int)
    worlds = np.arange(32, dtype=np.uint32)
    first = ((live & (np.uint32(0)-live)) >> worlds) == 1
    actions = data["actions"]
    prices = forced.reshape(640, 7)
    continuations = prices[np.arange(640), heads]
    capacities = prices.max(axis=1)
    shared = forced.sum(axis=1).max(axis=1)
    signed = np.array([[m.certified(2*d) for m in models] for d in COPIES])
    require((heads >= 0).all() and (winners.sum(axis=-1) <= continuations).all(),
            "invalid opening")
    require(not ((winners != positive) & signed[:, :, None, None]).any(), "false certificate")

    def count(array):
        return array.sum(axis=tuple(range(2, array.ndim)))

    stats = dict(
        wins=count(winners), spent=count(data["spent"]), gains=count(winners & ~winners[0]),
        losses=count(~winners & winners[0]), continuation=count(continuations),
        first_change=count(heads != heads[0]),
        switch=count(heads[:, :, ::2] != heads[:, :, 1::2]),
        changed_tree=count((actions != actions[0]).any(axis=-1)),
        changed_history=count(data["history"] != data["history"][0]),
        changed_leaf=count(live != live[0]), changed_charge=count(data["spent"] != data["spent"][0]),
        best_opening=count(continuations == capacities),
        false_positive=count(positive & ~winners), false_negative=count(~positive & winners),
        leaves=count(first), positive_cells=count(first & positive & ~winners),
        negative_cells=count(first & ~positive & winners), certificates=signed.astype(int),
    )
    # Each seed and each complete pair have equal weight. Matrix multiplication
    # uses exact small integers until converting paired differences to rates.
    rng = np.random.default_rng(261280)
    run_ids = rng.integers(0, 24, (20000, 24), dtype=np.int64)
    pair_ids = rng.integers(0, 320, (20000, 320), dtype=np.int64)
    seed_counts = np.stack([(run_ids == i).sum(axis=1) for i in range(24)], axis=1)
    totals = winners.reshape(4, len(models), 320, 64).sum(axis=3)
    rows = []
    for group in ("plan", "sample", "hand"):
        indices = [i for i, m in enumerate(models) if m.label.split("-")[0] == group]
        for r, copies in enumerate(COPIES):
            raw = {k: int(v[r, indices].sum()) for k, v in stats.items()}
            delta = totals[r, indices]-totals[0, indices]
            contrast = float(delta.mean()/64)
            lo = hi = None
            if len(indices) == 24:
                # Sampled seed totals per original pair, then gather sampled pairs.
                summed = seed_counts @ delta
                draw = np.take_along_axis(summed, pair_ids, axis=1).sum(axis=1)
                intervals = np.quantile(draw, [.025, .975], method="linear")/(64*delta.size)
                lo, hi = map(float, intervals)
            rows.append(dict(group=group, d=copies, fits=len(indices), values=raw,
                             difference=contrast, low=lo, high=hi))
    return dict(aggregate=rows, shared=int(shared.sum()), separate=int(capacities.sum()),
                per_actor={k: v.tolist() for k, v in stats.items()},
                pair_digest=checksum(totals))


def compute(source, scratch=None):
    models, inputs = roster()
    data, fingerprint, forced = run_population(models, source)
    if scratch is not None:
        np.savez_compressed(scratch/"copies.npz", **data)
    return dict(catalog=digest(SOURCE), checkpoints=inputs, labels=[m.label for m in models],
                moves=fingerprint, arrays={k: checksum(v) for k, v in data.items()},
                results=summarize(data, models, forced))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, default=BASE)
    parser.add_argument("--record", type=Path, help="fresh folder for the replay")
    args = parser.parse_args()
    if args.record:
        args.record.mkdir(parents=True, exist_ok=False)
    content = json.dumps(compute(args.deployment, args.record), sort_keys=True, separators=(",", ":"))
    if args.record:
        (args.record/"copies.json").write_text(content+"\n")
    else:
        require(content+"\n" == (HERE/"copies.json").read_text(), "refinement drift")
        print("All copies, trajectory checks, signs and intervals matched.")
