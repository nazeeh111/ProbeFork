"""Training populations and exactly permuted episode streams for strict matches."""

from __future__ import annotations

from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from probefork.realize import _decode
from tools.census import CASES, HOME, read

HERE = Path(__file__).resolve().parent
BANK = HOME / "results/models/smol-bank.npz"
PROTOCOL = "b04edbdb789b95d05c4fca538d3f00e02c28abd4028a8e3f217b2ac4dd318e8e"
SEEDS = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069)
MODES = ("together", "apart", "paired", "restricted", "replaced")
STREAM = 83_000_000
REPLACEMENT = 20261220


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plan():
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL, "changed strict study protocol")
    require(
        digest(CASES) == "aad4eb61034ba26156869ba0520f78f246bddb21be2ce30c5b95859725290962",
        "changed census data",
    )
    require(
        digest(BANK) == "469d218512d107b035edf6ffacb9fc3701c54556eb5f1001ea52068c2025c71b",
        "changed bank",
    )
    return PROTOCOL


@cache
def completions(singles, k):
    return tuple(sum(1 << j for j in subset) for subset in combinations(singles, k))


def control(a, b, rng):
    """Resolve the same original ties. Randomize the last response of singleton rows."""
    require(
        a.columns[:4] == b.columns[:4] and a.m == b.m == 5 and a.n == b.n == 16, "unmatched record"
    )
    x, y = a.columns[4], b.columns[4]
    # bit i indexes an old row, including both members of an old doubleton.
    patterns = [
        sum(((col >> i) & 1) << j for j, col in enumerate(a.columns[:4])) for i in range(16)
    ]
    singles = tuple(i for i, v in enumerate(patterns) if patterns.count(v) == 1)
    free = sum(1 << i for i in singles)
    fixed = x & ~free
    require(
        fixed == y & ~free and x.bit_count() == y.bit_count() and x != y, "incompatible endpoints"
    )
    choices = completions(singles, (x & free).bit_count())
    i, j = rng.choice(len(choices), 2, replace=False)
    return [(*a.columns[:4], fixed | choices[k]) for k in (i, j)]


def population():
    plan()
    rng = np.random.default_rng(REPLACEMENT)
    weights, strict, replaced, support = [], [], [], []
    for n, w, x, y, _, _ in read():
        if n != 16:
            continue
        a, b = _decode(5, x), _decode(5, y)
        strict.append([a.columns, b.columns])
        weights.append(w)
        replaced.append(control(a, b, rng))
        support.append([x, y])
    require(len(strict) == 1560 and sum(weights) == 161280, "training stratum changed")
    return {
        k: np.asarray(v, dtype=np.uint32)
        for k, v in dict(strict=strict, replaced=replaced, weights=weights, support=support).items()
    }


def schedule(seed, weights, steps):
    """Roll the second arm's entire draw, including its noise, in the Apart condition."""
    require(steps > 0 and steps % 2 == 0, "even number of updates required")
    g = np.random.default_rng(STREAM + seed)
    cum = np.cumsum(weights, dtype=np.int64)
    ranks = g.integers(cum[-1], size=(steps, 48), dtype=np.int64)
    index = np.searchsorted(cum, ranks, side="right").astype(np.uint16)
    orientation = g.integers(2, size=(steps, 48), dtype=np.uint8)
    rows = g.integers(16, size=(steps, 48), dtype=np.uint32)
    order = g.permuted(np.broadcast_to(np.arange(5, dtype=np.uint8), (steps, 48, 5)), axis=2)
    noise = g.gumbel(size=(steps, 48, 2, 3, 5)).astype(np.float32)
    return dict(index=index, orientation=orientation, rows=rows, order=order, noise=noise)


def arrange(data, draw, mode):
    """Every exogenous episode has a unique ID within one optimization seed."""
    require(mode in MODES, "unknown method")
    steps = len(draw["index"])
    ids = np.arange(steps * 96, dtype=np.uint32).reshape(steps, 48, 2)
    if mode == "apart":
        ids[:, :, 1] = np.roll(ids[:, :, 1], steps // 2, axis=0)
    ids = ids.reshape(steps, 96)
    pair = ids // 2
    side = (ids % 2) ^ draw["orientation"].ravel()[pair]
    ix = draw["index"].ravel()[pair]
    panels = data["replaced" if mode == "replaced" else "strict"]
    cols = panels[ix, side]
    perms = draw["order"].reshape(-1, 5)[pair]
    cols = np.take_along_axis(cols, perms, axis=2)
    rows = draw["rows"].ravel()[pair]
    noise = draw["noise"].reshape(-1, 3, 5)[ids].transpose(0, 2, 1, 3).copy()
    return ids, cols, rows, noise
