"""Check each saved numerical disagreement against the underlying integer response cells."""

import argparse
import ast
import gzip
import json
import math
import struct
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from tools.bindingfit import PROJECTION, STRICT, digest, require

from . import FOLDER, SEEDS


def first_batch(folder, seed):
    path = folder / f"draws/{seed}.npz"
    report = json.loads((folder / f"reports/max-{seed}.json").read_bytes())
    require(report["draws"] == digest(path), "archived draw digest")
    with ZipFile(path) as bank:
        raw = bank.read("indices.npy")
    require(raw[:8] == b"\x93NUMPY\x01\x00", "unexpected array format")
    start = 10 + int.from_bytes(raw[8:10], "little")
    fields = ast.literal_eval(raw[10:start].decode("latin1").strip())
    require(fields == {"descr": "<i8", "fortran_order": False,
                       "shape": (8 if seed == 233 else 512, 32)}, "draw shape")
    return struct.unpack_from("<32q", raw, start)


def cells(words, j, b, a):
    """Rebuild a message input from integers, before the smooth encoding."""
    require(a != j and 0 <= a < 5 and 0 <= j < 5 and b in (0, 1), "opening")
    n, h = {}, {}
    for u in (0, 1):
        for v in (0, 1):
            live = [w for w in words if (w >> j)&1 == u and (w >> a)&1 == v]
            n[u, v] = len(live)
            h[u, v] = 0
            for test in range(5):
                if test in (j, a):
                    continue
                high = sum((w >> test)&1 for w in live)
                h[u, v] += int(high == 1) + int(len(live)-high == 1)
    return sorted((n[b, v], h[b, v], h[b, 0]+h[b, 1], h[0, v]+h[1, v], sum(h.values()))
                  for v in (0, 1))


def check(folder, pilot=False):
    require(digest(STRICT) == PROJECTION, "training projection")
    with gzip.open(STRICT, "rb") as source:
        pairs = [tuple(map(int, row.split()[2:])) for row in source
                 if row.split(None, 1)[0] == b"16"]
    seeds = [233] if pilot else SEEDS
    draws = {seed: first_batch(folder, seed) for seed in seeds}
    base = Path(__file__).with_name("ties-pilot.json" if pilot else "ties.json")
    expected = json.loads(base.read_bytes())
    body = gzip.decompress(base.with_suffix(".jsonl.gz").read_bytes())
    require(expected["raw_difference_sha256"] == sha256(body).hexdigest(), "numerical data")
    summary = Counter()
    seen = set()
    across = 0
    for row in body.splitlines():
        item = json.loads(row)
        address = tuple(item[key] for key in
                        ("seed", "batch_index", "opening", "answer", "coordinate"))
        require(address not in seen, "duplicate discrepancy")
        seen.add(address)
        seed, i, j, b, coordinate = address
        require(0 <= i < 64 and 0 <= coordinate < 12, "update address")
        pair = draws[seed][i//2]
        require(0 <= pair < len(pairs), "representative")
        support = pairs[pair][i % 2]
        words = [w for w in range(32) if support & (1 << w)]
        tests = item["tests"]
        require(tests == sorted(set(tests)) and len(tests) >= 2, "candidate tests")
        inputs = [cells(words, j, b, a) for a in tests]
        changed = any(x != inputs[0] for x in inputs)
        require(changed == item["mixed_inputs"], "integer equivalence")
        across += int(changed)
        winners = []
        for source in ("torch_values", "numpy_values"):
            x = [float.fromhex(value) for value in item[source]]
            require(len(x) == len(tests) and all(map(math.isfinite, x)), "message values")
            winners.append({test for test, v in zip(tests, x, strict=True) if v == max(x)})
        left, right = winners
        require(left != right and (left | right) == set(tests), "unchanged maximizers")
        summary[f"{len(left)} to {len(right)}"] += 1
    require(len(seen) == expected["changed_maximizer_sets"], "changed set count")
    require(across == expected["changes_across_unequal_inputs"], "class count")
    return {"rechecked_coordinates": len(seen), "across_distinct_inputs": across,
            "number_of_maximizers_torch_to_numpy": dict(summary)}


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    cmd.add_argument("--pilot", action="store_true")
    args = cmd.parse_args()
    print(json.dumps(check(args.folder, args.pilot), indent=2, sort_keys=True))
