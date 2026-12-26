"""Compare independently reconstructed arrays and row-level statistics to the release."""

import csv
import json

import numpy as np

from . import (
    BASELINES,
    CATALOG,
    COHORTS,
    EVAL_CODE,
    PLAN,
    STUDY,
    digest,
    fingerprint,
    require,
)
from .inputs import inventory


def reject(check, *args):
    try:
        check(*args)
    except ValueError:
        return 1
    raise ValueError("tampering accepted", check.__name__)


def compare_array(name, array, expected):
    require(fingerprint(array) == expected, "array mismatch", name)


def compare_row(target, observed):
    require(set(target) == set(observed), "table schema")
    for k, value in target.items():
        item = observed[k]
        if isinstance(value, float):
            require(abs(value - float(item)) <= 5e-14, "rate mismatch", k, value, item)
        else:
            require(item == ("" if value is None else str(value)), "discrete field mismatch", k)


def check_tables(folder, tables):
    n = 0
    changes = {
        "training": "purchases",
        "per_seed": "identities",
        "summary": "both_best",
        "contrasts": "low",
        "certificates": "a",
    }
    for key, target in tables.items():
        with (folder / f"tables/{key}.csv").open(encoding="utf8", newline="") as f:
            data = csv.DictReader(f)
            require(sorted(data.fieldnames) == sorted(target[0]), "CSV header", key)
            for i, (row, prediction) in enumerate(zip(data, target, strict=True)):
                compare_row(prediction, row)
                if i == 0:
                    n += reject(compare_row, prediction, {**row, changes[key]: "-99999"})
    return n


def check_arrays(folder, record):
    altered = 0
    paths = {}
    for cohort, systems in record["archive"].items():
        for stage, hashes in systems.items():
            rel = f"{stage}/{cohort}.npz"
            file = folder / rel
            paths[rel] = digest(file)
            with np.load(file, allow_pickle=False) as z:
                require(sorted(hashes) == sorted(z.files), "array roster", rel)
                for field in hashes:
                    value = z[field]
                    compare_array(field, value, hashes[field])
                    if cohort in ("pilot", "aperture"):
                        # Change each array in memory after verifying the true version.
                        if value.dtype.kind == "U":
                            value.flat[0] = "!"
                        else:
                            value.flat[0] = int(value.flat[0]) ^ 1
                        altered += reject(compare_array, field, value, hashes[field])
        timer = f"time/{cohort}.json"
        paths[timer] = digest(folder / timer)
        charges = json.loads((folder / timer).read_bytes())
        require(
            set(charges) == {"projection", "classical", "learned", "verification"}
            and all(0 < x < float("inf") for x in charges.values()),
            "invalid CPU timing",
        )
    return paths, altered


def compare(folder, pilot, record):
    bank, reports, train, signs = inventory(folder, pilot)
    require(record["protocol"] == PLAN and record["pilot"] == pilot, "invalid study")
    require(record["reports"] == reports and record["labels"] == [*BASELINES, *bank], "roster mismatch")
    require(
        record["tables"]["training"] == train and record["tables"]["certificates"] == signs,
        "training inventory changed",
    )
    require(set(record["archive"]) == ({"pilot"} if pilot else set(COHORTS)), "missing archive")
    files, mutations = check_arrays(folder, record)
    manifest = dict(
        plan=PLAN,
        pilot=pilot,
        labels=record["labels"],
        reports=reports,
        archives=files,
        cohort=CATALOG,
        code={k: digest(STUDY / k) for k in EVAL_CODE},
    )
    path = folder / "evaluation.json"
    require(json.loads(path.read_bytes()) == manifest, "deployment manifest")
    mutations += check_tables(folder, record["tables"])
    decisions = {
        r["left"] + "-" + r["right"]: r["low"] > 0 for r in record["tables"]["contrasts"] if r["primary"]
    }
    require(len(decisions) == (0 if pilot else 5), "primary contrasts")
    result = dict(
        protocol=PLAN,
        draws=64 if pilot else 20000,
        seed=260092,
        decisions=decisions,
        evaluation=digest(path),
        analysis=digest(STUDY / "analyze.py"),
    )
    require(json.loads((folder / "tables/decision.json").read_bytes()) == result, "analysis manifest")
    return mutations
