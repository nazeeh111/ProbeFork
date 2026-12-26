"""Enumerate tiny analogues literally, then alter copies of actual receipts."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import gzip
from itertools import combinations
import json

from .audit import RESULTS
from .compare import check
from .partitions import Family, TASKS
from .tables import require, seed, summarize
from .trees import optimum, positions, replay, unrank


def all_trees(menu, depth):
    yield ()
    if depth:
        for t in menu:
            # Ordered node choices, including both stop contingencies.
            children = tuple(all_trees(tuple(k for k in menu if k != t), depth - 1))
            for right in children:
                for left in children:
                    yield t, left, right


def canonical(tree, words):
    if not tree:
        return True
    if not words:
        return False
    j, zero, one = tree
    return canonical(zero, [w for w in words if not w >> j & 1]) and canonical(
        one, [w for w in words if w >> j & 1]
    )


def brute(m, tables):
    items = list(all_trees(tuple(range(m)), 3))
    require(len(items) == 1 + m * (1 + (m - 1) ** 3) ** 2, "tree total")
    require(items == [unrank(m, i) for i in range(len(items))], "tree indexing")
    for table in tables:
        results = [replay(m, table, tree) for tree in items]
        best = max(results)
        optimal = [i for i, q in enumerate(results) if q == best and canonical(items[i], table)]
        forced = tuple(
            max(q for q, t in zip(results, items, strict=True) if t and t[0] == j) for j in range(m)
        )
        o = optimum(m, table)
        require(
            (o.best, o.forced, list(positions(o.trees))) == (best, forced, optimal),
            "incorrect optimum or tie set",
        )
    return len(tables) * len(items)


def literal(engine):
    trials = 0
    summary = {}
    for m, sizes, levels in ((3, range(1, 9), (0, 1, 2)), (4, (8,), (0,))):
        words = tuple(w for n in sizes for w in combinations(range(1 << m), n))
        for r in levels:
            reports = defaultdict(list)
            for t in words:
                reports[summarize(m, r, t)].append(t)
            for rep, group in reports.items():
                require(engine.solve(rep) == tuple(sorted(group)), "incomplete fiber")
            summary[f"{m}-{r}"] = [len(words), len(reports)]
        if m == 3:
            trials += brute(m, words)
        else:
            trials += brute(m, words[::2000])
    return {"supports_reports": summary, "literal_trees": trials}


def tamper(engine):
    with gzip.open(RESULTS / "examples-0.jsonl.gz", "rt", encoding="ascii") as f:
        source = json.loads(next(f))
    family = Family(5, engine.solve(summarize(5, 0, seed(True, 0))))
    prices = {task: family.solve(task)["bits"] for task in TASKS}
    check(family, 0, source, prices, True)

    def altered():
        x = deepcopy(source)
        x["supports"].pop()
        yield "missing support", x
        x = deepcopy(source)
        x["naive"] -= 1
        yield "wrong local baseline", x
        x = deepcopy(source)
        x["bits"]["joint"] -= 1
        yield "impossible bit price", x
        x = deepcopy(source)
        x["obstructions"]["count"].pop(0)
        yield "insufficient lower bound", x
        x = deepcopy(source)
        x["obstructions"]["count"][0] = [5, 6]
        yield "compatible pair", x
        x = deepcopy(source)
        x["codes"]["count"]["questions"][0]["yes"] = []
        yield "constant replacement", x
        x = deepcopy(source)
        x["codes"]["value"]["answers"][0][1]["value"]["neg_cost"] += 1
        yield "invalid purchase savings", x
        x = deepcopy(source)
        x["codes"]["openings"]["answers"][0][1]["openings"][0]["solved"] -= 1
        yield "wrong opening", x
        x = deepcopy(source)
        x["codes"]["policy"]["answers"][0][1]["tree"] = []
        yield "premature stop", x

    rejected = []
    for label, record in altered():
        try:
            check(family, 0, record, prices, True)
        except ValueError:
            rejected.append(label)
        else:
            raise ValueError("unrejected change", label)
    return rejected
