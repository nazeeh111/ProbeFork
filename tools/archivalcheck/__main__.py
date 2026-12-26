"""Recreate predictions before opening the released evaluation records."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .decisions import merge, weights
from .measurements import INPUTS, ROOT, check, designs
from .statistics import statistics


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def predict():
    rng = np.random.default_rng(261201)
    actors = weights()
    data = []
    for item, words in designs():
        row = {key: item[key] for key in ("id", "domain", "design", "group")}
        data.append({**row, **merge(words, rng.permutation(7).tolist(), actors)})
    return actors, data


def receipt(actors, data, tables):
    h = sha256()
    for row in data:
        h.update(encode(row) + b"\n")
    tests = 0
    paths = 0
    for item in data:
        for run in item["runs"].values():
            for result in run["runs"].values():
                paths += len(result["live"])
                tests += sum(result["spent"])
    return {
        "inputs": INPUTS,
        "normalized_replay": h.hexdigest(),
        "parameters": sha256(encode(actors)).hexdigest(),
        "designs": len(data),
        "methods": len(actors) + 6,
        "paths": paths,
        "purchases": tests,
        "source_scored": tables,
    }


def compare_record(actual, expected):
    ident = expected["id"]
    for key in expected.keys() - {"runs"}:
        check(encode(actual[key]) == encode(expected[key]), "design mismatch", ident, key)
    check(set(actual["runs"]) == {"3", "4"}, "missing horizon")
    for horizon, target in expected["runs"].items():
        value = actual["runs"][horizon]
        for key, expected_value in target["limits"].items():
            check(
                encode(value["limits"][key]) == encode(expected_value),
                "price mismatch",
                ident,
                horizon,
                key,
            )
        index = value["lookup"]
        check(set(index) == set(target["runs"]), "roster mismatch", ident, horizon)
        check(
            set(index.values()) == set(range(len(value["traces"])))
            and all(type(i) is int for i in index.values()),
            "invalid trace index",
        )
        for label, reference in target["runs"].items():
            actual_trace = value["traces"][index[label]]
            if encode(actual_trace) != encode(reference):
                mismatched = [k for k, v in reference.items() if actual_trace.get(k) != v]
                raise ValueError("different trajectory", ident, horizon, label, mismatched)


def compare(folder, actors, data):
    params = json.loads((folder / "weights.json").read_text())
    check(actors == params, "wrong parameters")
    with gzip.open(folder / "replay.jsonl.gz", "rt", encoding="utf8") as stream:
        for line, expected in zip(stream, data, strict=True):
            compare_record(json.loads(line), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="only reconstruct independent values")
    parser.add_argument("--folder", type=Path, default=ROOT / "results/archival")
    args = parser.parse_args()
    actors, data = predict()
    tables = statistics(data)
    report = receipt(actors, data, tables)
    if args.print:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
        return
    stored = json.loads(Path(__file__).with_name("receipt.json").read_text())
    check(stored == report, "independent receipt drift")
    compare(args.folder, actors, data)
    print(f"{report['paths']:,} trajectories, {report['purchases']:,} total purchases verified")


if __name__ == "__main__":
    main()
