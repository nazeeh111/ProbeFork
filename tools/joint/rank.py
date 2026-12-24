"""Check greedy entropy ordering on every realizable history up to a row limit."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from probefork import Observation, Table

from .greedy import certificate
from .portable import JointPolicy
from .study import SEEDS, emit, json_text, require


def compositions(total, count):
    if count == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for tail in compositions(total - first, count - 1):
                yield (first, *tail)


def violation(policy, numbers, remaining):
    """Extrema of the deployed score at each possible minority count.

    A column can be complemented without changing any head or the true
    minority count. Enumerate the polarity with <= half live ones.
    """
    a, b = policy.scales[remaining - 1]
    x, y = policy.heads
    u = sum(m * v for m, v in zip(numbers, x))
    v = sum(m * w for m, w in zip(numbers, y))
    ax, by = a * v * v, b * u * u
    choices = tuple(
        (
            sum(i * w for i, w in zip(rest, x[1:])),
            sum(i * w for i, w in zip(rest, y[1:])),
            rest,
        )
        for rest in product(*(range(size + 1) for size in numbers[1:]))
    )
    high = None
    for minority in range(numbers[0] // 2 + 1):
        largest = None
        start_x, start_y = minority * x[0], minority * y[0]
        for extra, other, tail in choices:
            f, g = start_x + extra, start_y + other
            score = ax * f * (u - f) + by * g * (v - g)
            if high is not None and score <= high[0]:
                return ((minority - 1, *high[1]), (minority, *tail))
            if largest is None or score > largest[0]:
                largest = (score, tail)
        high = largest
    return None


def witness(policy, numbers, remaining, pair):
    """Exhibit a realizable history and actual greedy choice against the package."""
    n = sum(numbers)
    h = len(numbers) - 1
    bins = []
    cursor = 0
    for size in numbers:
        bins.append(cursor)
        cursor += size

    def column(counts):
        return sum(
            ((1 << size) - 1) << start for start, size in zip(bins, counts, strict=True)
        )

    used = [
        column([x if d > j else 0 for d, x in enumerate(numbers)]) for j in range(h)
    ]
    low, high = map(column, pair)
    future = [low, high] + [low] * max(0, remaining - 2)
    table = Table(n, tuple(used + future))
    history = tuple((j, 0) for j in range(h))
    query = policy(Observation(table, history, remaining))
    live = table.survivors(history)
    require(
        query == h
        and (low & live).bit_count() < (high & live).bit_count()
        and 2 * (high & live).bit_count() <= live.bit_count(),
        "counterexample does not reproduce",
    )
    return dict(
        n=n,
        remaining=remaining,
        buckets=numbers,
        minority=[a[0] for a in pair],
        columns=table.columns,
        history=history,
        action=query,
        better_entropy=h + 1,
    )


def certify(saved, limit=22):
    policy = JointPolicy(saved)
    start = max(2, certificate(saved) + 1)
    for n in range(start, limit + 1):
        for h in range(4):
            for shape in compositions(n - 2, h + 1):
                numbers = (shape[0] + 2, *shape[1:])
                for remaining in range(1, 5 - h):
                    pair = violation(policy, numbers, remaining)
                    if pair is not None:
                        return dict(
                            through=n - 1,
                            limit=limit,
                            witness=witness(policy, numbers, remaining, pair),
                        )
    return dict(through=limit, limit=limit, witness=None)


def run(folder):
    proofs = {}
    for s in SEEDS:
        saved = json.loads((folder / f"basis/deploy/{s}.json").read_text())["basis"]
        summary = certify(saved)
        proofs[str(s)] = summary
        print(s, "always entropy through", summary["through"], flush=True)
    emit(folder / "greedy/rank.json", json_text(proofs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
