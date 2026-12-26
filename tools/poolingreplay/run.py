"""Rebuild all scores and terminal summaries before opening any producer result."""

from hashlib import sha256
import json
from math import factorial
import sys

import numpy as np

from . import CHUNKS, PROTOCOL, actors, digest, pin, require
from .groups import challenges, pilot
from .inputs import source
from .network import predictions
from .priority import archive
from .rates import tally
from .registry import inventory, load


def encode(value):
    return (
        json.dumps(value, default=str, allow_nan=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def hash_arrays(items, *names):
    h = sha256()
    for name in names:
        h.update(np.ascontiguousarray(items[name]))
    return h.hexdigest()


def rebuild(chunk, seeds, parameters):
    g = chunk.cases
    logits = predictions(chunk, seeds, parameters)
    controls, grouped = archive(chunk, logits)
    rows, den = tally(chunk, grouped)
    methods = [*actors(seeds), *controls]
    require(len(set(methods)) == len(methods) == len(rows), "method count")
    arrays = {
        **logits,
        **grouped,
        "ids": g.ids.astype(np.int32),
        "weights": g.weights,
        "bits": ((g.words[..., None] >> np.arange(g.m)) & 1).astype(np.uint8),
        "q": g.forced,
        "tests": g.cost,
        "optional": 256 * g.forced - g.optional,
        "strata": np.array(chunk.strata),
        "names": np.array(methods),
        "totals": rows,
        "denominators": den,
    }
    desc = {
        "n": g.n,
        "m": g.m,
        "arms": g.arms,
        "mass": int(g.weights.sum()),
        "paired": chunk.paired,
        "methods": len(methods),
        "priorities": factorial(g.m),
        "trees": len(methods) * g.arms * factorial(g.m),
        "logits": int(logits["first"].size),
        "masks": int(sum(logits[k].size for k in ("fmax", "smax", "emax"))),
        "grouped_rows": len(arrays["traces"]),
        "scores_sha256": hash_arrays(arrays, "first", "fmax", "smax", "emax"),
        "outcomes_sha256": hash_arrays(arrays, "traces", "positions", "totals"),
    }
    return arrays, desc


def read_parts(target, header):
    for key in header["chunks"]:
        with np.load(target / (key + ".npz"), allow_pickle=False) as data:
            yield dict(
                key=key,
                paired=header["chunks"][key]["paired"],
                **{
                    k: data[k]
                    for k in ("names", "ids", "weights", "strata", "totals", "denominators")
                },
            )


def create(folder, target, *, pilot_run=False):
    seeds, parameters, metadata = load(folder, pilot=pilot_run)
    target.mkdir(parents=True, exist_ok=False)
    populations = (pilot(),) if pilot_run else challenges()
    expected = ("pilot",) if pilot_run else CHUNKS
    details = {}
    files = {}
    for name, chunk in zip(expected, populations, strict=True):
        require(chunk.key == name, "wrong sequence")
        print("Reconstructing", name, file=sys.stderr, flush=True)
        arrays, details[name] = rebuild(chunk, seeds, parameters)
        filename = target / (name + ".npz")
        with filename.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        files[filename.name] = digest(filename)
        del arrays
    summary = dict(
        pilot=pilot_run,
        protocol=PROTOCOL,
        inputs={} if pilot_run else source(),
        chunks=details,
        **metadata,
    )
    if not pilot_run:
        from .statistics import report

        summary["statistics"] = report(list(read_parts(target, summary)))
    (target / "index.json").write_bytes(encode({"summary": summary, "files": files}))
    return summary


def validate(folder, target, *, pilot_run):
    pin()
    raw = json.loads((target / "index.json").read_bytes())
    header = raw["summary"]
    _, design, weights = inventory(folder, pilot=pilot_run)
    require(
        header["pilot"] == pilot_run
        and header["protocol"] == PROTOCOL
        and header["weights"] == weights
        and header["design"] == design,
        "run origin",
    )
    expected = ("pilot",) if pilot_run else CHUNKS
    require(
        set(header["chunks"]) == set(expected)
        and set(raw["files"]) == {k + ".npz" for k in expected},
        "run inventory",
    )
    require(header["inputs"] == ({} if pilot_run else source()), "public populations")
    for path, h in raw["files"].items():
        require(digest(target / path) == h, "damaged reconstruction", path)
    return header
