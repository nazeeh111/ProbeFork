"""Literal forward pass and adversarial checks for degeneracy and tied actions."""

from itertools import combinations, permutations
from math import exp, fsum

import numpy as np

from tools.bindingreplay.trees import Replay, literal

from . import POOLS, actors, require
from .groups import Chunk, challenges, combine, pilot, single_case
from .network import Openings, predictions
from .priority import compact
from .registry import load


def combine_literal(mode, vectors, valid, same, opposite):
    if mode == "max":
        return tuple(map(max, zip(*vectors, strict=True)))
    if mode == "mean" or not any(valid):
        indices = list(range(len(vectors)))
        scores = [0] * len(indices)
    else:
        indices = [i for i, w in enumerate(valid) if w]
        values = {"eligible": [0] * len(valid), "next": same, "opposite": opposite}[mode]
        scores = [values[i] for i in indices]
    highest = max(scores)
    weights = [exp(v - highest) for v in scores]
    return tuple(
        fsum(weights[j] * row[i] for j, i in enumerate(indices)) / fsum(weights)
        for row in zip(*vectors, strict=True)
    )


def tiny():
    """Use only subsets of one public training table. No learned vectors."""
    full = tuple(map(int, pilot().cases.words[0]))

    def valid(ws):
        return all(len({x >> j & 1 for x in ws}) == 2 for j in range(5))

    samples = [next(ws for ws in combinations(full, n) if valid(ws)) for n in (3, 4, 5, 6)]
    samples.append(full)
    stats = {
        "names": 0,
        "histories": 0,
        "empty_branches": 0,
        "absent_cells": 0,
        "literal_rows": 0,
        "mixed_last": 0,
    }
    orders = list(permutations(range(5)))
    rng = np.random.default_rng(7183)
    for words in samples:
        g = combine([0], [1], [single_case(words, 5)])
        net = Openings(g)
        values = rng.standard_normal((len(net.own), 4, 12))
        scores = np.linspace(-800, 800, len(net.answers))
        for mode in POOLS:
            actual = net.pool(values, scores, mode)
            expected = np.array(
                [
                    combine_literal(mode, v, ok, scores[p], scores[q])
                    for v, ok, p, q in zip(values, net.allowed, net.own, net.alternate, strict=True)
                ]
            )
            require(np.allclose(actual, expected, rtol=1e-13, atol=1e-13), "branch weighting", mode)
        stats["empty_branches"] += int(net.empty.sum())
        stats["absent_cells"] += int((g.count[0][~np.eye(5, dtype=bool)] == 0).sum())
        stats["histories"] += int(len(net.own))
        stats["names"] += len(words)

        evaluator = Replay(g)
        y, t = evaluator.yield3, evaluator.third
        stats["mixed_last"] += int(
            ((np.where(t > 0, y, 0).max(-1) > 0) & (np.where(t > 0, y, 1).min(-1) == 0)).sum()
        )

        # Include full ties, sparse ties, deterministic choices and terminal zero masks.
        def bank(v):
            allowed = v[0]
            raw = rng.integers(0, 32, (6, *allowed.shape), dtype=np.uint8) & allowed
            raw[0] = allowed
            return np.where(raw > 0, raw, allowed)

        f, s, e = map(bank, evaluator.legal)
        result, positions = compact(evaluator, 0, f, s, e)
        for k, ix in enumerate(positions):
            expected = evaluator.replay(f[k : k + 1], s[k : k + 1], e[k : k + 1])[0, :, :3]
            require(np.array_equal(result[ix], expected), "compressed tie disagreement")
            for i, p in enumerate(orders):
                truth = literal(words, p, f[k], s[k], e[k])
                require(np.array_equal(result[ix, i], truth), "literal tie disagreement")
                stats["literal_rows"] += len(words)
    require(min(stats.values()) > 0, "insufficient edge-case coverage", stats)
    return stats


def scalar(words, m, params, mode):
    """Recompute opening scores from literal cells and the affine layer parameters."""

    def linear(layer, x):
        values = []
        for row in params[layer + ".weight"]:
            values.append(fsum(float(w) * v for w, v in zip(row, x, strict=True)))
        return values

    def hidden(layer, x):
        z = linear(layer, x)
        return [
            v / (1 + exp(-v))
            for v in (value + float(b) for value, b in zip(z, params[layer + ".bias"], strict=True))
        ]

    def head(name, x):
        return linear(name + ".2", hidden(name + ".0", x))[0]

    t = m - 2
    out = []
    for j in range(m):
        embeddings = [[], []]
        split = [[], []]
        logits = [[], []]
        for a in range(m):
            if a == j:
                continue
            counts = {}
            tickets = {}
            for b in (0, 1):
                for c in (0, 1):
                    live = [w for w in words if (w >> j & 1, w >> a & 1) == (b, c)]
                    counts[b, c] = len(live)
                    tickets[b, c] = sum(
                        sum((w >> k & 1) == y for w in live) == 1
                        for k in range(m)
                        if k not in (a, j)
                        for y in (0, 1)
                    )
            for b in (0, 1):
                rows = []
                s = 0.0
                for c in (0, 1):
                    n, h = counts[b, c], tickets[b, c]
                    point = (n / (n + 1), n / (n + 4), h / (1 + h), h / (2 * t))
                    s += head("middle", point)
                    row = (tickets[b, 0] + tickets[b, 1]) / (4 * t)
                    col = (tickets[0, c] + tickets[1, c]) / (4 * t)
                    rows.append(hidden("cell", (*point, row, col, sum(tickets.values()) / (8 * t))))
                messages = tuple(map(fsum, zip(*rows, strict=True)))
                embeddings[b].append(hidden("follow", messages))
                logits[b].append(s)
                split[b].append(min(counts[b, 0], counts[b, 1]) > 0)
        summed = 0.0
        for b in (0, 1):
            pooled = combine_literal(mode, embeddings[b], split[b], logits[b], logits[1 - b])
            summed += head("opening", pooled)
        out.append(round(summed * 1e6))
    return out


def invariant(chunk, seeds, states, target):
    g = chunk.cases
    m = g.m
    # Keep one real pair, or the first two independent systems.
    repeat = 1 if chunk.paired else 2
    words = g.words[:2].tolist()
    perm = np.arange(m - 1, -1, -1)
    signs = np.arange(m) % 2

    def change(x):
        return sum(((x >> int(j) & 1) ^ int(signs[i])) << i for i, j in enumerate(perm))

    def rebuild(table):
        rows = [single_case(tuple(arm), m) for arm in table]
        sub = combine(g.ids[:repeat], g.weights[:repeat], rows)
        return Chunk(chunk.key, sub, chunk.strata[:repeat])

    left = predictions(rebuild(words), seeds, states)
    right = predictions(rebuild([[change(x) for x in arm[::-1]] for arm in words]), seeds, states)
    masks = np.array([change_mask(p, perm) for p in range(1 << m)])
    require(np.array_equal(left["first"][..., perm], right["first"]), "transformed logits")
    require(np.array_equal(masks[left["fmax"]], right["fmax"]), "transformed opening ties")
    j, b = np.indices((m, 2))
    actual = left["smax"][:, :, perm[j], b ^ signs[j]]
    require(np.array_equal(masks[actual], right["smax"]), "transformed follow-up ties")
    j, b, a, c = np.indices((m, 2, m, 2))
    actual = left["emax"][:, :, perm[j], b ^ signs[j], perm[a], c ^ signs[a]]
    require(np.array_equal(masks[actual], right["emax"]), "transformed final ties")
    count = 0
    for k, label in enumerate(actors(seeds[:1])):
        mode, s, pool = label.split(":")
        values = scalar(words[0], m, states[mode, int(s)], pool)
        require(np.array_equal(left["first"][k, 0], values), "scalar forward discrepancy", label)
        count += m
    orders = list(permutations(range(m)))
    examined = 0
    with np.load(target / (chunk.key + ".npz"), allow_pickle=False) as cache:
        index = cache["positions"]
        traces = cache["traces"]
        for name, data in left.items():
            require(np.array_equal(data, cache[name][:, :2]), "batch size dependence", name)
        for k in range(len(left["fmax"])):
            for i, table in enumerate(words):
                first = left["fmax"][k, i]
                second = left["smax"][k, i]
                third = left["emax"][k, i].swapaxes(1, 2)
                choices = (0, len(orders) // 3, len(orders) - 1)
                for r in choices:
                    run = literal(table, orders[r], first, second, third)
                    require(np.array_equal(traces[index[k, i], r], run), "direct name replay")
                    examined += len(table)
    return {
        "orientations": 2 * len(left["fmax"]),
        "scalar_scores": count,
        "hidden_name_replays": examined,
    }


def change_mask(bits, permutation):
    return sum(((bits >> int(j)) & 1) << i for i, j in enumerate(permutation))


def orientations(folder, target, *, pilot_run):
    seeds, states, _ = load(folder, pilot=pilot_run)
    keys = ["pilot"] if pilot_run else ["paired-00", "named-26", "circuit-00", "optics-00"]
    stream = (pilot(),) if pilot_run else challenges()
    out = {}
    for part in stream:
        if part.key in keys:
            out[part.key] = invariant(part, seeds, states, target)
        if len(out) == len(keys):
            break
    require(set(out) == set(keys), "orientation coverage")
    return out
