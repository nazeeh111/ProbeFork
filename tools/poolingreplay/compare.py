"""Compare frozen inputs and all expanded priority records, streaming by policy."""

from collections import Counter
import json
from math import factorial
from zipfile import ZipFile

import numpy as np

from tools.bindingreplay.comparison import check_array, read_records, roster

from tools.bindingreplay.population import load, orbit_check, compare_prior

from . import PROTOCOL, ROOT, digest, require


def identity(folder, header):
    meta = json.loads((folder / "evaluation.json").read_bytes())
    require(meta["pilot"] == header["pilot"] and meta["protocol"] == PROTOCOL, "wrong experiment")
    for field in ("weights", "design", "inputs"):
        require(meta[field] == header[field], "different inputs", field)
    scripts = [
        "pooling/evaluate.py",
        "pooling/population.py",
        "binding/evaluate.py",
        "binding/scoring.py",
        "binding/play.cpp",
    ]
    expected = {"experiments/" + name: digest(ROOT / "experiments" / name) for name in scripts}
    require(meta["evaluation"] == expected, "different evaluation sources")
    files = {}
    for tag in header["chunks"]:
        for filename in (f"deploy/{tag}.npz", f"time/{tag}.json"):
            files[filename] = digest(folder / filename)
        costs = json.loads((folder / f"time/{tag}.json").read_bytes())
        require(
            set(costs) == {"oracle_and_controls", "policies"}
            and all(type(x) in (float, int) and 0 < x < float("inf") for x in costs.values()),
            "timing records",
        )
    require(files == meta["results"], "deployment archive hashes")


def group(folder, target, key):
    archive = folder / f"deploy/{key}.npz"
    fields = {
        "ids": np.int32,
        "weights": np.int64,
        "bits": np.uint8,
        "names": None,
        "first": np.int32,
        "q": np.int64,
        "tests": np.int64,
        "batch": np.int64,
        "optional": np.int64,
        "fmax": np.uint8,
        "smax": np.uint8,
        "emax": np.uint8,
    }
    with np.load(target / (key + ".npz"), allow_pickle=False) as expected:
        counts = {}
        with np.load(archive, allow_pickle=False) as supplied:
            roster(supplied, [*fields, "actions"])
            for name, kind in fields.items():
                counts[name] = int(check_array(name, supplied[name], expected[name], kind))
        traces = expected["traces"]
        mapping = expected["positions"]
        width = expected["bits"].shape[-1]
        shape = (*mapping.shape, factorial(width), 3)
        with ZipFile(archive) as outer, outer.open("actions.npy") as reader:
            read_records(reader, (traces[indices] for indices in mapping), shape)
        return {
            "trees": int(np.prod(shape[:-1])),
            "logits": counts["first"],
            "masks": sum(counts[k] for k in ("fmax", "smax", "emax")),
            "responses": counts["bits"],
            "openings": counts["q"],
        }


def prior(target):
    pairs = load(6)
    recovered = np.full((len(pairs), 2, 6), -1, np.int64)
    for size in (26, 28, 30, 32, 34):
        with np.load(target / f"named-{size}.npz", allow_pickle=False) as z:
            ids = z["ids"]
            require(np.all(recovered[ids] == -1), "duplicate prior ID")
            recovered[ids] = z["q"].reshape(-1, 2, 6)
    require(np.all(recovered >= 0), "missing prior arm")
    compare_prior(pairs, recovered)
    return orbit_check(pairs)


def deployment(folder, target, header):
    identity(folder, header)
    counts = Counter()
    for tag, expected in header["chunks"].items():
        checked = group(folder, target, tag)
        for field in ("trees", "logits", "masks"):
            require(checked[field] == expected[field], "inconsistent record count", field)
        counts.update(checked)
    result = dict(counts)
    if not header["pilot"]:
        result["named_orbits"] = prior(target)
    return result
