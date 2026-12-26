"""Read only training columns and intersect bit sets to construct every observation."""

from __future__ import annotations

from collections import namedtuple
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PLAN = "8e36d69a8d840fcb76b1ebd08891cda8dc8606477382f595605f98eec5018007"
NATURAL = "224038a16baa384f90d96fb65ca4d22c29785141df68de698ae09e62574c93b9"
PLACED = "05ac0c343595eeb390adfefc15fba900d6f6b55b2e448136de0a938a8ae50a72"
Inputs = namedtuple("Inputs", "features valid reward words")


def require(ok, *details):
    if not ok:
        raise ValueError(*details)


def digest(data):
    return sha256(data).hexdigest()


def training(paired, pilot=False):
    folder, fingerprint = ("placement", PLACED) if paired else ("unknown", NATURAL)
    path = ROOT/"results"/folder/"data/train.jsonl.gz"
    with gzip.open(path, "rt") as f:
        records = list(map(json.loads, f))
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(digest(encoded.encode()) == fingerprint, folder, "catalog drift")
    pairs = (("x", "y"), ("x", "z")) if paired else (("left", "right"),)
    columns = [[r["columns"][i] for i in axes] for r in records for axes in pairs]
    matrix = np.asarray(columns, dtype=np.uint32)
    require(matrix.shape == (1024, 2, 7) and np.all(matrix < 65536), folder, "columns")
    return matrix[:64] if pilot else matrix


def states(d):
    # Partial observations as sorted tuples of (test, reading) pairs.
    return [tuple((j, (outcomes >> k) & 1) for k, j in enumerate(tests))
            for tests in combinations(range(7), d) for outcomes in range(1 << d)]


LEVELS = [states(d) for d in range(4)]


def indices(depth):
    lookup = {state: i for i, state in enumerate(LEVELS[depth+1])}
    pairs = [[lookup.get(tuple(sorted((*obs, (action, bit)))), 0)
              for action in range(7) for bit in range(2)] for obs in LEVELS[depth]]
    return torch.tensor(pairs, dtype=torch.int64).reshape(-1, 7, 2)


NEXT = [indices(d) for d in range(3)]


def pop(bits):
    return np.bitwise_count(bits).astype(np.int64)


def grid(columns, mode):
    # A world is one of 32 bits. A response column is its subset of positive worlds.
    cols = columns[:, 0] | (columns[:, 1] << 16)
    words = ((cols[:, :, None] >> np.arange(32)) & 1).transpose(0, 2, 1) @ (1 << np.arange(7))
    # Keep a single representative of every distinct complete word.
    reps = np.zeros(len(words), dtype=np.uint32)
    if mode == "net":
        for i, row in enumerate(words):
            reps[i] = sum(1 << int(j) for j in np.unique(row, return_index=True)[1])
    features, legal, pay = [], [], []
    for d, states_at_d in enumerate(LEVELS):
        live = np.full((len(cols), len(states_at_d)), 0xFFFFFFFF, dtype=np.uint32)
        for k, history in enumerate(states_at_d):
            for j, b in history:
                live[:, k] &= cols[:, j] if b else ~cols[:, j]
        one, two = live & 65535, live >> 16
        left, right = pop(one), pop(two)
        size, names = pop(live), pop(one | two)
        credit = (left == 1).astype(np.int64)+(right == 1) if mode == "assisted" else (
            names == 1)*size
        pay.append(torch.tensor(credit, dtype=torch.float64))
        small = []
        for j in range(7):
            yes = pop(live & cols[:, j, None])
            small.append(np.minimum(yes, size-yes))
        minority = np.stack(small, axis=-1)
        if d < 3:
            legal.append(torch.from_numpy(minority > 0))
        if d == 0:
            continue
        denom = size.clip(min=1)
        if mode == "net":
            different = pop(live & reps[:, None])
            x = []
            for k in [size, names, different, np.minimum(left, right), np.maximum(left, right)]:
                x.extend([k/32, 1/(k+1)])
            split = 2*minority/denom[:, :, None]
            x.extend([(minority > 0).mean(-1), split.mean(-1), split.max(-1)])
        else:
            common = left*right/16 if mode == "masked" else pop(one & two)
            x = [size, 1/denom, 2*common/denom]
        features.append(torch.from_numpy(np.stack(x, axis=-1)))
    return Inputs(features, legal, pay, torch.from_numpy(words))
