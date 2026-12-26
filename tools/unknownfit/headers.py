"""Check published NPY array bodies against a ledger from the independent refits.

Uses only the Python standard library. This verifies fingerprints, not the
correctness of training. Reproduce the optimizer separately for that check.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
from hashlib import sha256
from math import prod
from pathlib import Path
from zipfile import ZipFile

from . import DEFAULT, METHODS, PLAN, SEEDS, TRAIN, digest, require
from .circuits import encoding, identity

HERE = Path(__file__).resolve().parent
SIZES = {"<f8": 8, "<i8": 8, "|u1": 1, "|i1": 1}


def bodies(path):
    values = {}
    with ZipFile(path) as archive:
        for name in archive.namelist():
            require(name.endswith(".npy") and name[:-4] not in values, "array name")
            data = archive.read(name)
            require(data[:8] == b"\x93NUMPY\x01\x00", "NPY release format")
            start = 10 + int.from_bytes(data[8:10], "little")
            header = ast.literal_eval(data[10:start].decode("latin1").strip())
            size, kind = header["shape"], header["descr"]
            require(kind in SIZES and header["fortran_order"] is False, "dtype or layout")
            require(prod(size)*SIZES[kind] == len(data)-start, "body length")
            values[name[:-4]] = [list(size), kind, sha256(data[start:]).hexdigest()]
    return values


def read_ledger(cache):
    if cache is None:
        with gzip.open(HERE / "tensors.jsonl.gz", "rb") as records:
            return list(map(json.loads, records))
    expected = [f"{method}-{seed}.json" for seed in SEEDS for method in METHODS]
    require({p.name for p in cache.iterdir()} == set(expected), "private refit inventory")
    return [json.loads((cache / file).read_bytes()) for file in expected]


def verify(folder, ledger):
    receipt = json.loads((HERE / "receipt.json").read_bytes())
    expected = [(s, m) for s in SEEDS for m in METHODS]
    evaluated = [(z["config"]["seed"], z["config"]["method"]) for z in ledger]
    require(expected == evaluated, "refit order")
    draws = {}
    arrays = 0
    for (seed, method), item in zip(expected, ledger, strict=True):
        cfg = item["config"]
        require(cfg["plan"] == PLAN and cfg["training"] == TRAIN, "study pins")
        for name, code in cfg["sources"].items():
            require(digest(HERE / (name+".py")) == code, "refit source", name)
        if seed not in draws:
            draws[seed] = bodies(folder / f"draws/{seed}.npz")
            arrays += len(draws[seed])
        require(draws[seed] == cfg["schedule"], "draws", seed)
        pinned = receipt["seeds"][str(seed)]
        require(identity(cfg["initial"]) == pinned["initial"], "initialization", seed)
        require(identity(draws[seed]) == pinned["draws"], "schedule", seed)
        both = {}
        for part in ("training", "fit"):
            actual = bodies(folder / f"{part}/{method}-{seed}.npz")
            require(item[part] == actual, "tensor mismatch", seed, method, part)
            both[part] = actual
            arrays += len(actual)
        require(identity(both) == pinned[method], "receipt digest", method, seed)
    return arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--cache", type=Path, help="independently reconstructed fingerprints")
    parser.add_argument("--save", type=Path, help="new compressed JSON Lines file")
    args = parser.parse_args()
    records = read_ledger(args.cache)
    total = verify(args.folder, records)
    content = "".join(encoding(record)+"\n" for record in records).encode()
    if args.save:
        require(args.cache is not None, "supply the source refits")
        with args.save.open("xb") as out:
            out.write(gzip.compress(content, mtime=0))
    print(json.dumps({"arrays": total, "fits": len(records),
                      "uncompressed_sha256": sha256(content).hexdigest()}, indent=2))
