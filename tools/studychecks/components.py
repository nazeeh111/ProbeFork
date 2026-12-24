"""Range of verified singletons among exact certificate maximizers.

Run from the complete project root. Only the saved optical oracle records
and the Python standard library are needed. This descriptive comparison
uses one copy of each menu and budget, independent of training seeds.
"""

import gzip
import json
from collections import Counter
from functools import cache
from pathlib import Path


def extrema(words, budget):
    """Return count first, cost second and four different singleton limits."""
    n = len(words)
    columns = tuple(
        sum(1 << i for i, x in enumerate(bits) if x == "1") for bits in zip(*words, strict=True)
    )

    @cache
    def solve(mask, remaining):
        size = mask.bit_count()
        splits = {mask & col for col in columns} - {0, mask}
        if not splits:
            single = int(size == 1)
            return size, 0, single, single, single, single, single, size
        if remaining == 0:
            return (0,) * 8
        options = [(0,) * 8]  # A valid unresolved report.
        for one in splits:
            hi = solve(one, remaining - 1)
            lo = solve(mask ^ one, remaining - 1)
            values = [u + v for u, v in zip(hi, lo, strict=True)]
            values[1] += size
            options.append(tuple(values))
        total = max(x[0] for x in options)
        optimal = [x for x in options if x[0] == total]
        cost = min(x[1] for x in optimal)
        efficient = [x for x in optimal if x[1] == cost]
        possible, secondary_total = max((x[6], x[7]) for x in options)
        return (
            total,
            cost,
            min(x[2] for x in optimal),
            max(x[3] for x in optimal),
            min(x[4] for x in efficient),
            max(x[5] for x in efficient),
            possible,
            secondary_total,
        )

    value = solve((1 << n) - 1, budget)
    solve.cache_clear()
    return value


def run():
    fields = (
        "certified",
        "measurements",
        "min_id",
        "max_id",
        "efficient_min_id",
        "efficient_max_id",
        "id_optimum",
        "max_certified_at_id_optimum",
    )
    total = Counter()
    seen = set()
    with gzip.open(Path("results/oracles/optics-34.jsonl.gz"), "rt") as stream:
        for raw in stream:
            record = json.loads(raw)
            budget = record["budget"]
            for arm in ("left", "right"):
                task = record["id"], budget, arm
                if task in seen:
                    raise ValueError("Repeated optical task")
                seen.add(task)
                archive = record["arms"][arm]
                words = archive["rows"]
                values = extrema(words, budget)
                if values[:2] != (archive["count"], archive["cost"]):
                    raise ValueError(("Oracle differs", task))
                unique = sum(words.count(words[i]) == 1 for i in archive["certified"])
                if not values[4] <= unique <= values[5]:
                    raise ValueError(("Archived singleton count outside range", task))
                total.update(dict(zip(fields, values, strict=True)))
                total.update(
                    tasks=1,
                    trials=len(words),
                    published_id=unique,
                    can_trade=int(values[3] > values[2]),
                    can_trade_at_min_cost=int(values[5] > values[4]),
                    conflict=int(values[7] < values[0]),
                )
    expected = {
        (f"optics-{i:05d}", h, arm) for i in range(320) for h in (3, 4) for arm in ("left", "right")
    }
    if seen != expected:
        raise ValueError("Missing optical tasks")
    return dict(total)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
