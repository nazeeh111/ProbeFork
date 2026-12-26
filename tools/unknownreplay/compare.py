"""Verify every published component against the independent reconstruction."""

from collections import Counter
import csv
from fractions import Fraction as F
import json

import numpy as np

from . import ACTORS, CLASSICAL, COHORTS, MODES, PROTOCOL, SAMPLED, STUDY, digest, require
from .evidence import MEASURES


def manifest(folder, header, seeds):
    meta = json.loads((folder / "evaluation.json").read_bytes())
    tags = ("pilot",) if header["pilot"] else COHORTS
    archives = {}
    for tag in tags:
        for stage, ext in (("reference", "npz"), ("deployment", "npz"), ("time", "json")):
            name = f"{stage}/{tag}.{ext}"
            archives[name] = digest(folder / name)
        costs = json.loads((folder / f"time/{tag}.json").read_bytes())
        require(
            set(costs) == {"projection", "classical", "neural", "replay"}
            and all(type(x) in (int, float) and 0 < x < float("inf") for x in costs.values()),
            "stage timings",
        )
    check = {
        "plan": PROTOCOL,
        "seeds": list(seeds),
        "steps": 8 if header["pilot"] else 384,
        "reports": header["reports"],
        "archives": archives,
        "labels": [*CLASSICAL, *(f"{actor}-{s}" for s in seeds for actor in ACTORS)],
        "code": {f: digest(STUDY / f) for f in ("evaluate.py", "references.py")},
    }
    require(check == meta, "evaluation manifest")


def component(field, value, expected):
    require(value.shape == expected.shape and value.dtype == expected.dtype, "array layout", field)
    if not np.array_equal(value, expected):
        i = np.unravel_index(int(np.argmax(value != expected)), expected.shape)
        raise ValueError(
            "array disagreement", field, tuple(map(int, i)), str(value[i]), str(expected[i])
        )


def archives(folder, target, key):
    counter = Counter()
    for source, local in (("deployment", "worlds"), ("reference", "prices")):
        a = folder / f"{source}/{key}.npz"
        b = target / f"{local}-{key}.npz"
        with np.load(a, allow_pickle=False) as claim, np.load(b, allow_pickle=False) as direct:
            require(sorted(claim.files) == sorted(direct.files), "array inventory")
            for field in direct.files:
                data = direct[field]
                component(field, claim[field], data)
                counter[field if source == "deployment" else "reference_values"] += int(data.size)
    return counter


def read(folder, name, expected):
    with (folder / f"tables/{name}.csv").open("r", encoding="utf8", newline="") as f:
        table = csv.DictReader(f)
        require(sorted(table.fieldnames) == sorted(expected), "CSV schema", name)
        for row in table:
            require(None not in row and None not in row.values(), "CSV width", name)
            yield row


def training(folder, seeds, steps):
    missing = {(m, s) for m in MODES for s in seeds}
    exposure = Counter()
    columns = (
        "policy",
        "seed",
        "updates",
        "systems_seen",
        "presentations",
        "episodes",
        "purchases",
        "cpu",
        "wall",
    )
    for row in read(folder, "training", columns):
        mode, s = row["policy"], int(row["seed"])
        require((mode, s) in missing, "missing or duplicate fit")
        missing.remove((mode, s))
        label = f"{mode}-{s}"
        info = json.loads((folder / f"reports/{label}.json").read_bytes())
        for name in ("cpu", "wall"):
            require(0 < float(row[name]) == info[name] < float("inf"), "training time", label)
        with np.load(folder / f"draws/{s}.npz", allow_pickle=False) as draw:
            d = draw["systems"]
            require(
                d.dtype == np.int64
                and d.shape == (steps, 32)
                and int(row["systems_seen"]) == len(np.unique(d)),
                "training systems",
            )
            require(
                int(row["presentations"]) == d.size and int(row["updates"]) == steps,
                "training exposure",
            )
        episodes = 2 * d.size if mode in SAMPLED else 0
        require(int(row["episodes"]) == episodes, "training episodes")
        with np.load(folder / f"training/{label}.npz", allow_pickle=False) as record:
            rew = record["rewards"]
            require(
                np.all((0 <= rew) & (rew <= 1))
                and rew.shape == (steps, 64 if episodes else 32)
                and np.isfinite(record["norm"]).all()
                and np.isfinite(record["loss"]).all(),
                "training log",
            )
            purchases = 0
            if episodes:
                actions = record["actions"]
                purchases = int((actions != -1).sum())
                require(
                    np.isin(rew, [0, 1]).all()
                    and ((actions >= -1) & (actions <= 6)).all()
                    and int(row["purchases"]) == purchases == info["purchases"],
                    "sampled purchases",
                )
            else:
                require(
                    "actions" not in record and not row["purchases"] and info["purchases"] is None,
                    "analytic interaction claim",
                )
        exposure.update(
            fits=1,
            updates=steps,
            presentations=int(d.size),
            episodes=int(episodes),
            purchases=purchases,
        )
    require(not missing, "incomplete training table")
    return dict(exposure)


def numeric(key, value, ref, atol=0.0):
    if ref == "":
        require(value == "", "unexpected field", key)
    else:
        require(abs(float(value) - float(F(ref))) <= atol, "numeric disagreement", key, value, ref)


def rates(folder, records, sizes, *, aggregate):
    table = "summary" if aggregate else "per_seed"
    expected = {}
    for key, data in records.items():
        for name, rows in data["detail"].items():
            if aggregate:
                expected[key, name] = (data["summary"][name], len(rows) if name in ACTORS else 0)
            else:
                for seed, values in rows.items():
                    expected[key, name, seed] = (values, None)
    count = len(expected)
    extra = ("systems", "seeds", "yield_per_test") if aggregate else ("worlds", "seed")
    for row in read(folder, table, ("cohort", "policy", *extra, *MEASURES)):
        cohort = row["cohort"]
        address = (cohort, row["policy"])
        if not aggregate:
            address += (row["seed"],)
        require(address in expected, "unknown result", address)
        values, n = expected.pop(address)
        if aggregate:
            require(
                int(row["systems"]) == sizes[cohort] and int(row["seeds"]) == n, "wrong grouping"
            )
        else:
            require(int(row["worlds"]) == 32 * sizes[cohort], "world denominator")
        for k, v in values.items():
            numeric(k, row[k], v, 2e-15 if k == "yield_per_test" else 0)
    require(not expected, "incomplete result table", table)
    return count


def prices(folder, records, sizes):
    missing = {tag: r["optima"] for tag, r in records.items()}
    cols = tuple(next(iter(missing.values())))
    for row in read(folder, "optima", ("cohort", "systems", *cols)):
        key = row["cohort"]
        require(key in missing and int(row["systems"]) == sizes[key], "optimizer cohort")
        for k, v in missing.pop(key).items():
            numeric(k, row[k], v)
    require(not missing, "missing price results")
    return len(records)


def compare_interval(row, ref):
    require(row["primary"] == str(ref["primary"]), "primary status")
    require(int(row["positive"]) == ref["positive"], "positive seeds")
    for name in ("coverage", "difference", "low", "high"):
        numeric(name, row[name], ref[name], 5e-14)


def hypotheses(folder, records, pilot):
    pending = {
        (key, r["left"], r["right"]): r for key, part in records.items() for r in part["effects"]
    }
    count = len(pending)
    decisions = {}
    for row in read(
        folder,
        "contrasts",
        ("cohort", "left", "right", "primary", "difference", "low", "high", "positive", "coverage"),
    ):
        key = tuple(row[k] for k in ("cohort", "left", "right"))
        require(key in pending, "comparison label", key)
        ref = pending.pop(key)
        compare_interval(row, ref)
        if ref["primary"]:
            decisions[key[1] + "-" + key[2]] = F(ref["low"]) > 0
    require(not pending and len(decisions) == (0 if pilot else 4), "incomplete comparisons")
    expected = dict(
        protocol=PROTOCOL,
        bootstrap=64 if pilot else 20000,
        decisions=decisions,
        seed=250152,
        evaluation=digest(folder / "evaluation.json"),
    )
    require(
        json.loads((folder / "tables/decision.json").read_bytes()) == expected,
        "wrong directional decisions",
    )
    return count, decisions


def check(folder, target, header, seeds):
    manifest(folder, header, seeds)
    counts = Counter()
    records = {}
    sizes = {}
    for key, value in header["cohorts"].items():
        info = archives(folder, target, key)
        require(
            info["live"] == value["counts"]["world_paths"]
            and info["maximizers"] == value["counts"]["tie_masks"],
            "wrong path counts",
        )
        counts.update(info)
        records[key] = json.loads((target / f"metrics-{key}.json").read_bytes())
        sizes[key] = value["counts"]["systems"]
    n, decisions = hypotheses(folder, records, header["pilot"])
    return {
        "matched": dict(counts),
        "decisions": decisions,
        "tables": {
            "training": training(folder, seeds, 8 if header["pilot"] else 384),
            "contrasts": n,
            "optima": prices(folder, records, sizes),
            "per_seed": rates(folder, records, sizes, aggregate=False),
            "summary": rates(folder, records, sizes, aggregate=True),
        },
    }
