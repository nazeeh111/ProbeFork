"""Compare fresh estimates with every row in the released reports."""

from __future__ import annotations

import csv
import json
from hashlib import sha256
from math import isclose

import numpy as np

from . import MAIN, NAMES, NEW, PINS, POPULATION, ROOT, SEEDS, STRICT, digest, require
from .estimates import interval


def logical_digest(path):
    """The evaluation manifest binds sorted array records inside the ZIP container."""
    accumulator = sha256()
    with np.load(path, allow_pickle=False) as arrays:
        for name in sorted(arrays.files):
            values = arrays[name]
            header = f"({name!r}, {values.dtype.str!r}, {values.shape!r})"
            accumulator.update(header.encode("ascii"))
            accumulator.update(memoryview(np.ascontiguousarray(values)))
    return accumulator.hexdigest()


def provenance(folder, inventory, weight_digest):
    """Check published manifests against input digests. Do not import source modules."""
    inventory["evaluation.json"] = digest(folder / "evaluation.json")
    meta = json.loads((folder / "evaluation.json").read_bytes())
    require(
        meta["population"] == POPULATION
        and meta["protocol"] == PINS["experiments/namedsix/PROTOCOL.md"],
        "evaluation design changed",
    )
    expected = {
        f"{group}/{k}": value for group in ("six", "seven") for k, value in meta[group].items()
    }
    require(set(expected) == {k for k in inventory if k.endswith(".npz")}, "deployment file list")
    for name, target in expected.items():
        require(logical_digest(folder / name) == target, f"changed array content in {name}")
    sources = (
        "experiments/evaluate.py",
        "experiments/namedsix/engine.cpp",
        "experiments/namedsix/evaluate.py",
        "experiments/namedsix/graphs.py",
        "experiments/run.json",
        "experiments/smol.py",
        "experiments/strict/evaluate.py",
        "experiments/train.py",
        "probefork/selector.py",
        "tools/sixcheck/seven.json",
    )
    require(meta["sources"] == {k: digest(ROOT / k) for k in sources}, "deployment source drift")
    weights = {
        name.replace(":", "-")
        for name in NAMES[2:]
        if name.partition(":")[0] not in ("smol_init", "strict_initial", "init")
    }
    require(set(meta["weights"]) == weights, "incomplete weight manifest")
    if weight_digest is not None:
        pins = sorted((k.replace("-", ":"), v) for k, v in meta["weights"].items())
        require(
            sha256(json.dumps(pins).encode()).hexdigest() == weight_digest,
            "deployment manifest refers to different weights",
        )


def check(path, index, expected):
    """Read by declared key. Reject missing, extra or duplicated data and nonfinite cells."""
    pending = dict(expected)
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        schema = set(index) | set(next(iter(pending.values())))
        require(
            rows.fieldnames
            and len(rows.fieldnames) == len(schema)
            and set(rows.fieldnames) == schema,
            f"wrong {path.name} header",
        )
        for i, row in enumerate(rows, 2):
            key = tuple(row[k] for k in index)
            require(
                set(row) == schema and key in pending and None not in row.values(),
                f"unexpected {path.name} line {i}, {key}",
            )
            for field, want in pending.pop(key).items():
                cell = row[field]
                if isinstance(want, tuple):
                    observed = tuple(map(float, cell.split()))
                    ok = len(observed) == len(want) and all(
                        isclose(x, float(y), rel_tol=0.0, abs_tol=1e-13)
                        for x, y in zip(observed, want, strict=True)
                    )
                elif isinstance(want, (int, str)):
                    ok = cell == str(want)
                else:
                    ok = isclose(float(cell), float(want), rel_tol=0.0, abs_tol=1e-13)
                require(ok, f"{path.name} line {i} {field}, observed {cell} expected {want}")
    require(not pending, f"missing {len(pending)} rows in {path.name}")
    return len(expected)


def comparisons(strict):
    if strict:
        yield "strict_together", "strict_apart"
        yield "strict_together", "strict_replaced"
        yield "strict_paired", "strict_together"
        yield "strict_paired", "strict_initial"
    else:
        for b in ("smol_standard", "smol_init", "smol_ordinary"):
            yield "smol", b
    for actor in STRICT if strict else MAIN:
        for b in (actor, "shared", "step_entropy"):
            yield "step_" + actor, b


def estimates(scope, controls, roles):
    def successes(policy, seed):
        if policy == "shared":
            return controls["shared"]
        return roles[policy]["" if policy == "step_entropy" else str(seed)]["success"]

    for strict, seeds in ((False, SEEDS), (True, NEW)):
        for a, b in comparisons(strict):
            values = tuple(successes(a, s) - successes(b, s) for s in seeds)
            bands = interval(values, strict)
            yield (
                (scope, "success", a, b),
                {
                    "diff": bands["estimate"],
                    "level": 0.95,
                    "lo": bands["lo"],
                    "hi": bands["hi"],
                    "positive": bands["favoring"],
                    "equal": values.count(0),
                    "by_seed": values,
                },
            )


def exact(metrics):
    return {**metrics, **{k + "_fraction": str(v) for k, v in metrics.items()}}


def compare(folder, inventory, info, individuals, means, weight_digest=None):
    provenance(folder, inventory, weight_digest)
    labels = ("ordered_pairs", "full_groups", "restricted_groups", "full_same", "restricted_same")
    measures = ("random", "shared", "oracle", "fixed", "full", "restricted", "oracle_tests")
    controls, by_seed, policies, contrasts = {}, {}, {}, {}
    for scope, record in info.items():
        controls[(scope,)] = {
            "records": record["orbits"],
            **{k: record[k] for k in labels},
            **exact({k: record[k] for k in measures}),
        }
        roles = individuals[scope]
        for policy, members in roles.items():
            for seed, values in members.items():
                by_seed[scope, policy, seed] = exact(values)
            policies[scope, policy] = {"runs": len(members), **means[scope][policy]}
        contrasts.update(estimates(scope, record, roles))

    counts = {}
    for label, fields, data in (
        ("information", ("rows",), controls),
        ("per_seed", ("rows", "policy", "seed"), by_seed),
        ("policies", ("rows", "policy"), policies),
        ("contrasts", ("rows", "metric", "a", "b"), contrasts),
    ):
        key = f"tables/{label}.csv"
        counts[label] = check(folder / key, fields, data)
        inventory[key] = digest(folder / key)
    return counts
