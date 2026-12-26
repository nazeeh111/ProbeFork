"""Exhaustive pricing on fixed public records, including their unseen completions."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from functools import cache

from probefork import (
    BatchMargins, Clarification, Oracle, Table, clarification_tables,
)
from probefork.profiles import _seven_records
from tools.batchcheck.catalog import cases

TASKS = ("count", "value", "openings", "policy", "joint")


def require(ok, *args):
    if not ok:
        raise RuntimeError(*args)


def population(name):
    if name in ("five", "six"):
        for k, i, w, a, b in cases():
            if k == name:
                yield i, w, (a, b)
    elif name == "seven":
        for i, rec in enumerate(_seven_records()):
            yield i, 1, (Table(34, rec[5:12]), Table(34, (*rec[5:11], rec[12])))
    elif name == "examples":
        for i, compact in enumerate((True, False)):
            yield i, 1, clarification_tables(compact=compact)
    else:
        raise ValueError("unknown cohort")


def support(t):
    return sum(1 << sum(b << j for j, b in enumerate(row)) for row in t.rows())


def check_tree(t, answer):
    """Execute every possible measurement on its actual candidates."""
    solved = spent = 0
    for row in range(t.n):
        history = ()
        while (j := answer.choose(history)) is not None:
            require(len(history) < 3 and j not in dict(history), "illegal action")
            history += ((j, t.read(row, j)),)
        spent += len(history)
        solved += int(t.survivors(history).bit_count() == 1)
    return solved, spent

def check(report, short, limit):
    problem = Clarification(report, limit=limit)
    family = problem.family
    codes = {task: problem.solve(task, limit=limit) for task in TASKS}
    require(len(set(family.supports)) == len(family.supports), "duplicate support")
    signatures = set()
    openings = set()
    counts = set()
    for table in family.tables():
        reconstructed, bits = BatchMargins.collect(table, 3, resolution=report.resolution)
        require(reconstructed == report, "false completion")
        signatures.add(bits)
        exact = Oracle(table)
        value, q = exact.value(3), exact.q(3)
        counts.add(value.solved)
        openings.add(q)
        for task, code in codes.items():
            answer = code.read(code.send(table))
            if task in ("count", "joint"):
                require(answer.count == value.solved, "wrong count")
            if task in ("value", "joint"):
                require(answer.value == value, "wrong value")
            if task in ("openings", "joint"):
                require(answer.openings == q, "wrong forced value")
            if task in ("policy", "joint"):
                require(check_tree(table, answer) == (value.solved, -value.neg_cost), "policy")
    sizes = {task: len(code.questions) for task, code in codes.items()}
    record = dict(
        supports=[format(s, "x") for s in family.supports],
        tables=len(problem.representatives),
        signatures=len(signatures),
        counts=sorted(counts),
        openings=len(openings),
        bits=sizes,
        joint=[asdict(q) for q in codes["joint"].questions],
        obstructions={k: v.conflicts for k, v in codes.items() if v.conflicts},
    )
    if not short:
        record["codes"] = {k: dict(questions=[asdict(q) for q in v.questions],
                                   answers=[(b, asdict(a)) for b, a in v.answers])
                           for k, v in codes.items()}
    return record

def audit(name, resolution, limit, progress):
    records = []
    w = Counter()
    hist = defaultdict(Counter)

    @cache
    def price(report):
        return check(report, name != "examples", limit)

    for i, weight, tables in population(name):
        if progress and i % (10 if name == "seven" else 100) == 0:
            print(name, resolution, i, len(records), "arm records", flush=True)
        for side, table in enumerate(tables):
            report, bits = BatchMargins.collect(table, 3, resolution=resolution)
            item = price(report)
            base = len(bits)
            require(format(support(table), "x") in item["supports"], "missing input", name, i)
            require(base >= item["bits"]["joint"], "minimum longer than decoder")
            records.append(dict(index=i, arm=side, weight=weight, naive=base, **item))
            w.update(arms=weight)
            for k, v in {
                "naive": base, "supports": len(item["supports"]), "signatures": item["signatures"],
                "counts": len(item["counts"]), "openings_distinct": item["openings"],
                "tables": item["tables"], **item["bits"]
            }.items():
                hist[k][v] += weight
                w[k] += weight*v
    sizes = price.cache_info()
    price.cache_clear()
    require(records, "empty input")
    return dict(cohort=name, resolution=resolution, representatives=len(records),
                reports=sizes.misses, totals=dict(w), distributions=dict(hist)), records
