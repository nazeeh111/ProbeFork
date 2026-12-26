"""Per-arm audit and exact weighted summaries over the three public catalogs."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from gzip import open as gzopen
from hashlib import sha256
import json

from .compare import check, signature, support_id
from .partitions import Family, TASKS
from .tables import ROOT, records, require, seed, summarize

RESULTS = ROOT / "tools" / "codecheck" / "results"
COHORTS = {"examples": None, "five": 5, "six": 6, "seven": 7}


def examples(m):
    if m is not None:
        yield from records(m)
        return
    for i, ds in enumerate(((0, 1, 2), (0, 1, 4, 5))):
        yield i, 1, tuple(seed(i == 0, d) for d in ds)


def example(family):
    report = {}
    for task in ("count", "policy", "joint"):
        data = family.solve(task, details=True)
        for field in data["local_witnesses"]:
            for e in field["edges"]:
                e[2:] = [format(support_id(family.supports[i]), "x") for i in e[2:]]
        report[task] = data
    return report


def targets(family, r, paid):
    naive, signatures = signature(family, r)
    return {
        "naive": naive,
        "signatures": signatures,
        "tables": len(family.unique),
        "supports": len(family.supports),
        "openings_distinct": len({o.forced for o in family.targets}),
        "counts": len({o.best[0] for o in family.targets}),
        **paid,
    }


def audit(cohort, r, engine, verify=True):
    m = COHORTS[cohort]
    stem = f"{cohort}-{r}"
    weighted = Counter()
    hist = defaultdict(Counter)
    digest = sha256()
    source = iter(())
    total, obs = Counter(), Counter()
    details = {}
    reports = set()

    @lru_cache(maxsize=12)
    def price(report):
        supports = engine.solve(report)
        family = Family(report[0], supports)
        prices = {task: family.solve(task)["bits"] for task in TASKS}
        return family, prices, targets(family, r, prices)

    # The released records are only needed to compare. The reconstruction
    # can also run with no access to them at all.
    if verify:
        with gzopen(RESULTS / (stem + ".jsonl.gz"), "rt", encoding="ascii") as f:
            source = iter([json.loads(s) for s in f])
    for i, weight, arms in examples(m):
        for side, t in enumerate(arms):
            report = summarize(m or (5 + i), r, t)
            reports.add(report)
            family, prices, metrics = price(report)
            require(t in family.supports, "source missing", stem, i, side)
            if m is None and r == side == 0:
                details[str(5 + i)] = example(family)
            total.update(
                records=1,
                supports=len(family.supports),
                vectors=len(family.unique),
                names=len(family.supports) * len(t),
            )
            weighted["arms"] += weight
            for metric, result in metrics.items():
                weighted[metric] += weight * result
                hist[metric][str(result)] += weight
            packed = [i, side, weight, sorted(support_id(a) for a in family.supports), metrics]
            digest.update((json.dumps(packed, sort_keys=True) + "\n").encode("ascii"))
            if verify:
                row = next(source)
                require(
                    [row["index"], row["arm"], row["weight"]] == [i, side, weight],
                    "population drift",
                    stem,
                    i,
                    side,
                )
                check(family, r, row, prices, m is None)
                obs.update({task: len(items) for task, items in row["obstructions"].items()})

    price.cache_clear()
    outputs = {
        **total,
        "reports": len(reports),
        "arm_weight": weighted["arms"],
        "mean_bits": {k: str(Fraction(weighted[k], weighted["arms"])) for k in ("naive", *TASKS)},
        "joint_distribution": dict(hist["joint"]),
        "sha256": digest.hexdigest(),
    }
    if verify:
        require(next(source, None) is None, "extra recorded arms", stem)
        original = json.loads((RESULTS / (stem + ".json")).read_bytes())
        computed = dict(
            cohort=cohort,
            resolution=r,
            representatives=total["records"],
            reports=len(reports),
            totals=dict(weighted),
            distributions=dict(hist),
        )
        require(computed == original, "different summary", stem)
    return outputs, sum(obs.values()), details
