"""Exact rational integration of local greedy ties on the two-address family."""

from __future__ import annotations

import argparse
from fractions import Fraction
from functools import cache
from hashlib import sha256
import json
from math import lcm
from pathlib import Path

import numpy as np

from .search import HERE, Search, checksum, require, roster


def design(k, arm):
    """Construct reply words directly in the public order of the depth example."""
    n = 1 << k
    pairs = []
    for x in range(n):
        pos = x+n*x
        for i in (0, 1):
            pairs.append((pos, i, i ^ (x.bit_count() % 2) ^ arm))
    odds = [j for j in range(n) if j.bit_count() % 2]
    for odd in odds:
        for coordinate in range(k):
            even = odd ^ (1 << coordinate)
            if odd <= 2 and even in (0, 3):
                readings = [int((odd == 1) != (even == 0))]*2
            else:
                readings = [0, 1]
            for i in readings:
                pairs.append((odd+n*even, i, 1-i))
    pairs.extend((odd+n*(odd ^ 1)+n*n, 0, 0) for odd in odds)
    words = tuple(x[0]+(2*n*n)*x[z] for z in (1, 2) for x in pairs)
    require(len(words) == (2*k+5)*n, "population")
    cols = tuple(sum((word >> j & 1) << row for row, word in enumerate(words))
                 for j in range(2*k+2))
    return len(pairs), cols


def average(search, choices):
    """Each node selects independently, even for identical survivor sets."""
    # With at most m actions, one more split introduces a denominator
    # dividing lcm(1,...,m). Work in these units until the root.
    multiple = lcm(*range(1, search.width+1))
    scales = [multiple**j for j in range(search.height+1)]

    @cache
    def visit(stage, node):
        remaining = search.height-stage
        layer = search.levels[stage]
        mass = int(layer.sizes[node])
        mask = int(choices[stage][node]) if remaining else 0
        if not mask:
            require(not layer.links[node], "missing informative purchase")
            win = mass if layer.names[node] == 1 else 0
            return scales[remaining]*win, 0, win, win, 0, 0
        wins = spend = high = most = 0
        low, least = mass, remaining*mass
        ways = mask.bit_count()
        while mask:
            bit = mask & -mask
            mask -= bit
            left, right = layer.links[node][bit.bit_length()-1]
            a, b = visit(stage+1, left), visit(stage+1, right)
            wins += a[0]+b[0]
            spend += a[1]+b[1]
            low = min(low, a[2]+b[2])
            high = max(high, a[3]+b[3])
            least = min(least, a[4]+b[4]+mass)
            most = max(most, a[5]+b[5]+mass)
        factor = multiple//ways
        return wins*factor, spend*factor+mass*scales[remaining], low, high, least, most

    w, c, low, high, least, most = visit(0, 0)
    visit.cache_clear()
    who = [v[0] for j, v in enumerate(search.openings) if int(choices[0][0]) >> j & 1]
    mean = Fraction(w, scales[-1])
    price = Fraction(c, scales[-1])
    opening = Fraction(sum(who), len(who))
    require(low <= mean <= high <= max(who) and mean <= opening, "tie bounds")
    require(least <= price <= most, "expenditure")
    return [str(mean), str(price), low, high, least, most, str(opening), min(who), max(who)]


def evaluate(k, models, scratch=None):
    both = {}
    for arm in (0, 1):
        tag = "AB"[arm]
        n, columns = design(k, arm)
        graph = Search(n, columns, k+1)
        forced = ([3 << k]*k+[1 << k]*k if not arm else [1 << k]*k+[3 << k]*k)
        require([z[0] for z in graph.openings] == forced+[1 << k, 2 << k], "prices")
        masks = graph.choices(models)
        if scratch is not None:
            np.savez_compressed(scratch/f"depth-{k}{tag}.npz",
                                **{f"d{d}h{h}": array for (d, h), array in masks.items()})
        roots = [masks[0, h][0].tolist() for h in range(1, k+2)]
        outcomes = {}
        for cap in sorted({2, k, k+1}):
            selected = [masks[stage, min(cap, k+1-stage)] for stage in range(k+1)]
            results = []
            seen = {}
            for i in range(len(models)):
                choice = [layer[:, i] for layer in selected]
                key = sha256(b"".join(t.tobytes() for t in choice)).digest()
                if key not in seen:
                    seen[key] = average(graph, choice)
                results.append(seen[key])
            outcomes[str(cap)] = results
        both[tag] = dict(names=n, columns=columns, openings=graph.openings,
                         optimum=graph.best, roots=roots, outcomes=outcomes,
                         states=[len(lev.states) for lev in graph.levels],
                         masks={f"d{d}h{h}": checksum(m) for (d, h), m in masks.items()})
        print(k, tag, both[tag]["states"], graph.best, flush=True)
    require(both["A"]["roots"][:k] == both["B"]["roots"][:k], "shallow opening mismatch")
    return both


def compute(scratch=None):
    models, inputs = roster(depth=True)
    return dict(checkpoints=inputs, labels=[p.label for p in models],
                signs=[p.certified(2) for p in models],
                fields=["wins", "cost", "low", "high", "least", "most",
                        "optimal_continuation", "min_opening", "max_opening"],
                examples={str(k): evaluate(k, models, scratch) for k in range(2, 6)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="fresh folder for all intermediate moves")
    args = parser.parse_args()
    if args.record:
        args.record.mkdir(parents=True, exist_ok=False)
    content = json.dumps(compute(args.record), sort_keys=True, separators=(",", ":"))+"\n"
    if args.record:
        (args.record/"depth.json").write_text(content)
    else:
        require(content == (HERE/"depth.json").read_text(), "depth receipt drift")
        print("Exact tie averages and all action masks verified.")
