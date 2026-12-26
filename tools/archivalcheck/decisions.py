"""Reconstruct laws, adaptive prices and deployed policies without the study solver."""

from collections import defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations

import numpy as np

from .measurements import INPUTS, ROOT, check, digest

SEEDS = tuple(range(26001, 26025))
START = 2**32 - 1
METHODS = ("public", "assisted", "fixed", "entropy", "rollout", "replan")


def weights():
    """Recreate default small weights. No experiment or simulator imports."""
    import torch

    torch.set_num_threads(1)
    paths = sorted(
        ROOT / f"results/placement/fit/{mode}-{s}.npz" for mode in ("plan", "sample") for s in SEEDS
    )
    lines = "\n".join(f"{digest(path)} {path.name}" for path in paths)
    check(sha256(lines.encode()).hexdigest() == INPUTS["weights"], "weight hashes")
    params = {"hand": [3.0, 1.0, -2.0]}
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            linear = torch.nn.Linear(2, 1, dtype=torch.float64)
        params[f"initial-{seed}"] = [
            x * 0.05 for x in (*linear.weight.tolist()[0], linear.bias.item())
        ]
    for p in paths:
        with np.load(p, allow_pickle=False) as data:
            check(set(data.files) == {"weight", "bias"}, "parameter names")
            params[p.stem] = [*data["weight"][0].tolist(), data["bias"].item()]
    check(np.isfinite(list(params.values())).all(), "nonfinite utility")
    return params


def names(mask):
    return ((mask & 65535) | (mask >> 16)).bit_count()


def leaf(mask):
    """Return masks of public and assisted winners."""
    low, high = mask & 65535, mask & ~65535
    return (
        mask if names(mask) == 1 else 0,
        (low if low.bit_count() == 1 else 0) | (high if high.bit_count() == 1 else 0),
    )


def batches(words):
    """Enumerate all fixed experiments and per-world shortest proofs."""
    families, least = {}, [8] * 32
    for bits in range(128):
        cells = defaultdict(int)
        for i, word in enumerate(words):
            cells[word & bits] |= 1 << i
        families[bits] = list(cells.values())
        for group in cells.values():
            if names(group) == 1:
                for i in range(32):
                    if (group >> i) & 1:
                        least[i] = min(least[i], bits.bit_count())
    return families, least


def objectives(live):
    """Six additive objectives. Compare within each pair/triple lexicographically."""
    p, a = (x.bit_count() for x in leaf(live))
    return (p, 0), (a, 0), (a, p), (a, -p), (a, 0, p), (a, 0, -p)


def plus(one, two, charge):
    def add(i, x, y):
        if i in (2, 3):
            return x[0] + y[0], x[1] + y[1]
        score = x[0] + y[0], x[1] + y[1] - charge
        return score if i < 2 else (*score, x[2] + y[2])

    return tuple(add(i, u, v) for i, (u, v) in enumerate(zip(one, two, strict=True)))


def merge(words, order, params):
    """Share cell geometry across horizons and utility heads."""
    lookup, minimum = batches(words)
    tests = {j: sum(((w >> j) & 1) << i for i, w in enumerate(words)) for j in order}
    a, b, c = np.array(list(params.values())).T

    @cache
    def branches(mask):
        return {
            j: (mask ^ (mask & col), mask & col)
            for j, col in tests.items()
            if 0 < (mask & col) < mask
        }

    @cache
    def optimal(mask, h):
        candidates = {-1: objectives(mask)}
        if h > 0:
            for j, (u, v) in branches(mask).items():
                candidates[j] = plus(optimal(u, h - 1)[0], optimal(v, h - 1)[0], mask.bit_count())

        def key(i):
            return max(candidates, key=lambda j: candidates[j][i])

        return (tuple(map(max, zip(*candidates.values()))), (key(0), key(1)), candidates)

    @cache
    def terminal(size, count):
        return 3.0 * size * np.tanh(4.0 * (a / size + 2 * b * (size - count) / size + c))

    @cache
    def planner(mask, h):
        children = branches(mask)
        if not h or not children:
            return terminal(mask.bit_count(), names(mask)), None
        v = np.stack([planner(u, h - 1)[0] + planner(w, h - 1)[0] for u, w in children.values()])
        # Interior maxima use full precision. Only deployed actions use the rounded logits.
        choices = np.array(list(children))[np.rint(v * 1_000_000).argmax(axis=0)]
        return v.max(axis=0), choices.tolist()

    @cache
    def fixed(mask, h):
        eligible = tuple(branches(mask))

        def wins(batch):
            cells = lookup[sum(1 << j for j in batch)]
            return sum(x.bit_count() for m in cells if names(x := m & mask) == 1)

        tests = max(combinations(eligible, min(len(eligible), h)), key=wins)
        return wins(tests), tests

    @cache
    def entropy(mask):
        return min(
            branches(mask),
            key=lambda j: abs(2 * branches(mask)[j][0].bit_count() - mask.bit_count()),
        )

    @cache
    def greedy(mask, h):
        if not h or not branches(mask):
            return leaf(mask)[0].bit_count()
        return sum(greedy(m, h - 1) for m in branches(mask)[entropy(mask)])

    @cache
    def rule(label, mask, h, budget):
        options = branches(mask)
        if label == "public" or label == "assisted":
            return optimal(mask, h)[1][int(label == "assisted")]
        if label == "entropy":
            return entropy(mask)
        if label == "rollout":
            return max(options, key=lambda j: sum(greedy(m, h - 1) for m in options[j]))
        if label == "fixed":
            return next((j for j in fixed(START, budget)[1] if j in options), -1)
        check(label == "replan", label)
        if h == budget:
            return max(options, key=lambda j: sum(fixed(m, h - 1)[0] for m in options[j]))
        return fixed(mask, h)[1][0]

    def play(label, budget, index=None):
        tree = [-1] * ((1 << budget) - 1)
        held = [0] * 32
        spent = [0] * 32
        finishes = []

        def walk(mask, h, node):
            choice = -1
            if h and branches(mask):
                choice = (
                    rule(label, mask, h, budget) if index is None else planner(mask, h)[1][index]
                )
                tree[node] = choice
            if choice != -1:
                for answer, child in enumerate(branches(mask)[choice]):
                    walk(child, h - 1, 2 * node + 1 + answer)
            else:
                finishes.append(leaf(mask))
                for world in range(32):
                    if (mask >> world) & 1:
                        check(not held[world], "overlapping leaves")
                        held[world] = mask
                        spent[world] = budget - h

        walk(START, budget, 0)
        check(all(held), "unreachable world")
        return {
            "tree": tree,
            "live": held,
            "spent": spent,
            "public": sum(p for p, _ in finishes),
            "assisted": sum(q for _, q in finishes),
        }

    def solve(h):
        values, _, forced = optimal(START, h)
        bounds = {
            "low": -values[3][-1],
            "high": values[2][-1],
            "cheap_low": -values[5][-1],
            "cheap_high": values[4][-1],
        }
        runs = {label: play(label, h) for label in METHODS}
        runs.update({label: play(label, h, i) for i, label in enumerate(params)})
        for i, goal in enumerate(("public", "assisted")):
            best, negative = values[i]
            bounds[goal], bounds[goal + "_cost"] = best, -negative
            bounds[goal + "_openings"] = [[forced[j][i][0], -forced[j][i][1]] for j in range(7)]
            check(
                runs[goal][goal].bit_count() == best and sum(runs[goal]["spent"]) == -negative,
                "tree does not attain bound",
                goal,
            )
            check(all(rec[goal].bit_count() <= best for rec in runs.values()), "invalid policy")
        check(runs["fixed"]["public"].bit_count() == fixed(START, h)[0], "fixed batch")
        check(
            bounds["low"]
            <= bounds["cheap_low"]
            <= runs["assisted"]["public"].bit_count()
            <= bounds["cheap_high"]
            <= bounds["high"]
            <= bounds["public"]
            <= sum(x <= h for x in minimum),
            "inconsistent limits",
        )
        return {"limits": bounds, "runs": runs}

    results = {str(h): solve(h) for h in (3, 4)}
    for f in (branches, optimal, terminal, planner, fixed, entropy, greedy, rule):
        f.cache_clear()
    return {"minimum": minimum, "priority": order, "runs": results}
