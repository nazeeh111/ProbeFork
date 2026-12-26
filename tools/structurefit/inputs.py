"""Recover circuit columns from gates and rebuild the three interventions."""

from __future__ import annotations

import gzip
import json

import numpy as np

from tools.placementfit.cells import digest, require
from tools.unknownfit.circuits import check, identity

from . import CATALOG, PROTOCOL, ROOT, SIZE


def circuits(path, start=145000000):
    require(
        digest((ROOT / "experiments/structure/PROTOCOL.md").read_bytes()) == PROTOCOL,
        "protocol changed",
    )
    with gzip.open(path, "rb") as stream:
        records = list(map(json.loads, stream))
    require(len(records) == SIZE, "catalog size")
    config = {"domain": "circuit", "mode": "train", "kind": "paired", "n": 16, "m": 6, "budget": 3}
    previous = start - 1
    systems, menus, rows = set(), set(), []
    for i, record in enumerate(records):
        require(all(record[k] == v for k, v in config.items()), i, "circuit specification")
        require(previous < record["seed"] < start + 1_000_000, i, "seed range or order")
        require(record["id"] == f"train-{i:05d}", i, "training sequence")
        previous = record["seed"]
        system, signatures, pair = check(record)
        require(system not in systems and menus.isdisjoint(signatures), i, "training overlap")
        systems.add(system)
        menus.update(signatures)
        rows.append(pair)
    catalog = identity(records)
    if start == 145000000:
        require(catalog == CATALOG, "training catalog changed")
    return np.asarray(rows, dtype=np.int64), catalog


def joint_counts(columns):
    """Four cross-setting counts in the order 00, 01, 10, 11, for each test."""
    left, right = columns[:, 0], columns[:, 1]
    both = np.bitwise_count(left & right)
    return np.stack(
        (
            16 - np.bitwise_count(left | right),
            np.bitwise_count(right) - both,
            np.bitwise_count(left) - both,
            both,
        ),
        axis=-1,
    )


def shuffle(columns):
    source = np.broadcast_to(np.arange(16), (SIZE, 1, 7, 16))
    old = np.random.default_rng(261410).permuted(source, axis=-1)
    require(np.array_equal(np.sort(old, axis=-1), source), "invalid name permutation")
    bits = (columns[..., None] >> old) & 1
    packed = np.packbits(bits, axis=-1, bitorder="little")
    result = packed.view("<u2").reshape(columns.shape).astype(np.int64)
    require(np.array_equal(joint_counts(columns), joint_counts(result)), "joint counts")
    return result


def iid(generator):
    one = generator.integers(65536, size=(SIZE, 1, 7), dtype=np.int64)
    pair = np.repeat(one, 2, axis=1)
    slot = generator.integers(7, size=SIZE, dtype=np.int64)
    rows = np.arange(SIZE)
    while rows.size:
        pair[rows, 1, slot[rows]] = generator.integers(65536, size=len(rows), dtype=np.int64)
        rows = rows[pair[rows, 1, slot[rows]] == pair[rows, 0, slot[rows]]]
    require(np.all(np.sum(pair[:, 0] != pair[:, 1], axis=1) == 1), "IID setting change")
    return pair


def pools(columns):
    result = {
        "circuit": columns,
        "shuffle": shuffle(columns),
        "iid": iid(np.random.default_rng(261411)),
        "fixed": np.repeat(columns[:, :1], 2, axis=1),
    }
    for label, array in result.items():
        require(array.shape == (SIZE, 2, 7) and array.dtype == np.int64, label, "layout")
        require(np.all((0 <= array) & (array < 65536)), label, "column range")
    return result
