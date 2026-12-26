"""Study coordinates and self-contained record reader. No planner imports."""

from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments" / "unknown"
DATA = ROOT / "results" / "unknown" / "data"
PLAN = "db366f9ac5cf01e2dbf72159bd6ab6d80a8e2aba2b9f1032504d814b4a089192"
COHORTS = "03d9d8fba0e93a921c972b734f406a0e01053f2dd88e8dca28d974fcce4700c1"
RECEIPT = "5b21881f5561131fa3f43587dc33c361364bb86451c3d25817d62e416c30ffbe"
ARMS = ("base", "left", "right", "control")


def require(condition, *message):
    if not condition:
        raise ValueError(*message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(canonical(obj).encode()).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, "input changed", path.name)
    return data


def unique(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), "duplicate JSON field")
    return out


def details():
    checked(EXP / "PROTOCOL.md", PLAN)
    specs = json.loads(checked(EXP / "cohorts.json", COHORTS))
    receipt = json.loads(checked(DATA / "receipt.json", RECEIPT))
    require(receipt["cohorts"] == COHORTS, "stale cohort list")
    return specs, receipt


def rows(name):
    specs, receipt = details()
    spec, saved = specs[name], receipt["generated"][name]
    filename = DATA / (name + ".jsonl.gz")
    with gzip.open(filename, "rt", encoding="utf-8") as f:
        records = [json.loads(line, object_pairs_hook=unique) for line in f]
    require(len(records) == spec["count"], "unexpected record count", name)
    require(digest(records) == saved["logical"], "record digest", name)
    skipped = set(saved["unmatched"] + saved["collision"])
    require(
        len(skipped) == len(saved["unmatched"]) + len(saved["collision"]),
        "repeated skip",
    )
    expected = set(range(spec["start"], spec["start"] + len(skipped) + spec["count"]))
    require(skipped < expected, "skipped seed not in cohort")
    for i, (row, seed) in enumerate(
        zip(records, sorted(expected - skipped), strict=True)
    ):
        require(
            row["seed"] == seed and row["id"] == f"{name}-{i:05d}", "record sequence", i
        )
        require(
            row["domain"] == spec["domain"] and row["mode"] == spec["mode"], "cohort"
        )
        require(
            (row["n"], row["m"], row["budget"], row["kind"]) == (16, 6, 3, "paired"),
            "invalid dimensions",
        )
    return records


def views(record):
    """Reconstruct the two aligned response lists in raw column order."""

    def row_words(columns):
        return tuple(
            sum(((x >> i) & 1) << j for j, x in enumerate(columns)) for i in range(16)
        )

    return tuple(row_words(record["columns"][arm]) for arm in ("left", "right"))


def compare(path, result):
    old = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(canonical(result) == canonical(old), "receipt differs", path)
