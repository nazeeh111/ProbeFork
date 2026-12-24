"""Reconstruct every feature, score, tie, action, row count and measurement cost."""

from __future__ import annotations

import sys
from fractions import Fraction

import numpy as np
import torch

from tools import check_census as census
from tools import check_contexts as checks
from tools.strictcheck import records
from tools.strictcheck.deploy import outcomes
from tools.strictcheck.population import CENSUS, require

from .streams import MODES, SEEDS

MODELS = tuple(f"{m}:{s}" for s in SEEDS for m in MODES)
NAMES = ("entropy", "last", *MODELS)


def scores(folder, models=MODELS):
    """Check all full-feature scores against final weights, including the unused inputs."""
    checks.load_numeric(strict=True)
    with np.load(folder / "deploy/logits.npz", allow_pickle=False) as archive:
        require(sorted(archive.files) == ["bank", "logits", "names"], "invalid scoring fields")
        require(archive["names"].tolist() == list(models), "wrong model order")
        x, values = archive["bank"], archive["logits"]
    with np.load(CENSUS / "logits.npz", allow_pickle=False) as source:
        require(np.array_equal(source["bank"], x), "different feature bank")
    require(
        x.dtype == values.dtype == np.dtype("f4")
        and x.shape == (1846, 34)
        and values.shape == (len(models), 1846)
        and np.isfinite(x).all()
        and np.isfinite(values).all(),
        "unexpected numeric scores",
    )
    lookup = {row.tobytes(): i for i, row in enumerate(x.astype("<f4", copy=False))}
    require(len(lookup) == len(x), "duplicated feature vectors")
    bank = records.bank()
    mask = np.ones((len(x), 1), dtype=bool)
    inputs = torch.from_numpy(x[:, None, :])
    with torch.no_grad():
        for name, published in zip(models, values, strict=True):
            mode, seed = name.split(":")
            cfg, state = checks.load_weights(
                folder / "weights" / f"{mode}-{seed}.safetensors", bank
            )
            require(cfg["mode"] == mode and cfg["seed"] == int(seed), f"wrong checkpoint {name}")
            model = checks.actor(int(seed), bank)
            model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()}, strict=True)
            expected = checks.logits(model, inputs, mask)[:, 0].numpy()
            require(np.array_equal(expected, published), f"wrong logits {name}")
    return lookup, values


def read(folder, n, samples, names=NAMES):
    rows = [r for r in samples if r[0] == n]
    name = f"rows{n}.npz"
    with np.load(CENSUS / name, allow_pickle=False) as src:
        graph = {k: src[k] for k in ("support", "nodes", "features", "last", "weights", "q")}
    require(
        np.array_equal(graph["support"], [r[2:4] for r in rows])
        and np.array_equal(graph["weights"], [r[1] for r in rows])
        and np.array_equal(graph["q"], [q for r in rows for q in r[4:]])
        and int(graph["weights"].sum()) == census.SIZES[n],
        "graph and census disagree",
    )
    with np.load(folder / "deploy" / name, allow_pickle=False) as archive:
        require(sorted(archive.files) == ["events", "names", "ties"], "unexpected decisions")
        require(archive["names"].tolist() == list(names), "wrong roster")
        events, ties = archive["events"], archive["ties"]
    require(
        events.shape == (len(names), 2 * len(rows), 120, 4)
        and ties.shape == (len(names), len(graph["nodes"]))
        and events.dtype == ties.dtype == np.uint8,
        "invalid evaluation shape",
    )
    return graph, events, ties


def geometry(n, g, keys, seen):
    """Label archived nodes by the set of response words that could still be true.

    The integer support sets determine the features and the continuation edges.
    The saved graph is used only to align observations for comparison.
    """
    nodes = g["nodes"]
    roots = g["support"].ravel()
    words = np.zeros(len(nodes), dtype="u4")
    depth = np.full(len(nodes), -1, dtype="i1")
    depth[: len(roots)] = 3
    words[: len(roots)] = roots
    levels = {}
    for h in (3, 2, 1, 0):
        where = np.flatnonzero(depth == h)
        support, reverse = np.unique(words[where], return_inverse=True)
        size = np.bitwise_count(support)
        active = (size > 1) & (h > 0)
        terminal = np.where(active, -1, (size == 1).astype("i1"))
        yes = support[:, None] & records.COLUMNS
        no = support[:, None] ^ yes
        a, b = np.bitwise_count(no), np.bitwise_count(yes)
        balance = np.minimum(a, b) * active[:, None]
        valid = balance > 0
        last = ((a == 1).astype("i1") + (b == 1)) * valid * (h == 1)
        features = np.full(valid.shape, -1, dtype="i4")
        for i, j in zip(*np.where(valid), strict=True):
            key = census.action_key(n, h, int(no[i, j]), int(yes[i, j]))
            raw = census.encoded(key)
            require(raw in keys and seen.setdefault(raw, key) == key, "feature mismatch")
            features[i, j] = keys[raw]
        require(
            np.array_equal(terminal[reverse], nodes[where, 0])
            and np.array_equal(balance[reverse], nodes[where, 1::3])
            and np.array_equal(last[reverse], g["last"][where])
            and np.array_equal(features[reverse], g["features"][0, where]),
            f"features or split geometry at {n}/{h}",
        )
        ends = np.stack((no, yes), axis=-1)
        if h:
            parent, action = np.where(valid[reverse])
            ix = (2 + 3 * action)[:, None] + np.arange(2)
            dst = nodes[where[parent, None], ix]
            require(
                (dst > where[parent, None]).all()
                and (dst < len(nodes)).all()
                and (depth[dst] == -1).all(),
                "impossible branch",
            )
            expect = ends[reverse[parent], action]
            words[dst] = expect
            depth[dst] = h - 1
            require(np.array_equal(words[dst], expect), "conflicting branch annotations")
        levels[h] = support, active, balance, features, last, ends, where, reverse
    require((depth >= 0).all(), "orphaned states")
    return levels


def choices(stage, logits, archived, first, stop, names):
    """Score all legal splits on this level, accepting every exact maximizer."""
    _, _, balance, features, last, _, where, reverse = stage
    legal = balance > 0
    ids = np.empty((len(balance), stop - first), dtype="u1")
    for k in range(first, stop):
        if k == 0:
            points = balance
        elif k == 1:
            points = 11 * last + balance
        else:
            points = logits[k - 2][features]
        scores = np.where(legal, points, -np.inf)
        top = legal & (scores == scores.max(1, keepdims=True))
        masks = np.packbits(top, axis=1, bitorder="little")[:, 0]
        ids[:, k - first] = masks
        require(np.array_equal(masks[reverse], archived[k, where]), f"wrong top set {names[k]}")
    return ids


def evaluate(levels, g, events, ties, logits, first, stop, names=NAMES):
    """Play a block of policies under all common priorities without following saved edges."""
    width = stop - first
    previous, *_, where, _ = levels[0]
    require(not ties[first:stop, where].any(), "terminal action")
    codes = np.broadcast_to(
        (np.bitwise_count(previous) == 1).astype("i4")[:, None], (len(previous), width)
    )
    values = np.zeros((2, 120, 4), dtype="u1")
    values[1, :, 0::2] = 1
    for h in (1, 2, 3):
        stage = levels[h]
        support, active, balance, _, _, children, *_ = stage
        best = choices(stage, logits, ties, first, stop, names)
        ix = np.flatnonzero(active)
        tasks = np.zeros((len(ix), width, 17), dtype="i4")
        tasks[:, :, 0] = np.bitwise_count(support[ix])[:, None]
        tasks[:, :, 1] = best[ix]
        tasks[:, :, 2:7] = balance[ix, None, :]
        for j in range(5):
            choose = np.flatnonzero(balance[ix, j] > 0)
            pair = children[ix[choose], j]
            pos = np.searchsorted(previous, pair)
            require(np.array_equal(previous[pos], pair), "missing continuation")
            tasks[choose, :, 7 + 2 * j] = codes[pos[:, 0]]
            tasks[choose, :, 8 + 2 * j] = codes[pos[:, 1]]
        patterns, inv = census.separate(tasks.reshape(-1, 17))
        solved = outcomes(patterns, values)
        ref = inv.reshape(len(ix), width)
        if h == 3:
            roots = g["support"].ravel()
            root = np.searchsorted(support[ix], roots)
            require(np.array_equal(support[ix][root], roots), "root missing")
            for k in range(first, stop):
                final = solved[ref[root, k - first]]
                require(
                    np.array_equal(final[:, :, :4], events[k]),
                    f"direct or replanned decision differs for {names[k]}",
                )
                yield names[k], final
            return
        distinct, pointers = census.separate(solved[:, :, [1, 4, 3, 5]].reshape(len(solved), -1))
        values = np.empty((len(distinct) + 1, 120, 4), dtype="u1")
        values[:-1] = distinct.reshape(-1, 120, 4)
        values[-1] = [1, 0, 1, 0]
        codes = np.full((len(support), width), len(distinct), dtype="i4")
        codes[ix] = pointers[ref]
        previous = support


def weighted(n, name, result, weights, q):
    """Sum over all rows of each arm before weighting the ordered pair."""
    w = weights.astype("i8")
    pair = w.repeat(2)
    reached = q.max(1)
    totals = {}
    for i in (0, 1):
        label = ("step_" if i else "") + name
        first = result[:, :, 2 * i]
        success = result[:, :, 2 * i + 1]
        usage = result[:, :, 4 + i]
        forced = q[np.arange(len(q))[:, None], first]
        both = (forced == reached[:, None]).reshape(-1, 2, 120).all(axis=1)
        switch = first[::2] != first[1::2]
        require((success <= forced).all() and (usage <= 3 * n).all(), "impossible evaluation")
        totals[label] = {
            key: Fraction(int(pair @ array.sum(1, dtype="i8")), 2 * n * 120)
            for key, array in (("opening", forced), ("success", success), ("tests", usage))
        }
        for key, array in (("both", both), ("switch", switch)):
            totals[label][key] = Fraction(int(w @ array.sum(1, dtype="i8")), 120)
    return totals


def replay(folder, samples, *, pilot=False):
    names = ("entropy", "last", *(f"{m}:907" for m in MODES)) if pilot else NAMES
    keys, logits = scores(folder, names[2:])
    seen, totals, stats = {}, {}, []
    for n in census.SIZES:
        graph, events, ties = read(folder, n, samples, names)
        levels = geometry(n, graph, keys, seen)
        rates = totals[n] = {}
        for first in range(0, len(names), 48):
            stop = min(len(names), first + 48)
            for name, result in evaluate(levels, graph, events, ties, logits, first, stop, names):
                rates.update(weighted(n, name, result, graph["weights"], graph["q"]))
        require(len(rates) == 2 * len(names), "incomplete replay")
        stats.append(
            {
                "rows": n,
                "pairs": len(graph["weights"]),
                "nodes": len(graph["nodes"]),
                "arm_policy_orders": events.size // 4,
                "row_policy_orders": n * events.size // 4,
            }
        )
        print(f"{n} rows, every policy and priority replayed", file=sys.stderr, flush=True)
        del levels, graph, events, ties
    return totals, {
        "logits": logits.size,
        "observed_features": len(seen),
        "policies": len(names),
        "priorities": len(census.ORDERS),
        "sizes": stats,
    }
