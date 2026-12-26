"""Fixed-batch counts. No action values, search trees or experimental outcomes as inputs."""

from __future__ import annotations

from gzip import open as gzopen
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np

from probefork import Table
from probefork.profiles import _named_records
from probefork.realize import _decode, seed as seed_pair

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = "6dbd636f1e6ffa1382eedfb269940a5e051174aab33dca5d9e598d4916ed2eb6"
SOURCE = {
    "strict": "76b14e6db48a46d8bae35d440911b4d84ed8ac09c4a5f7beaa2300e614306af7",
    "named": "c20a55f774e07d839d2964c8cf57c880862bfcd6c0592b16990eeaeb716487ed",
}
SEEDS = tuple(range(23101, 23117))
VIEWS = ("joint", "marginal", "total")
MODES = (*VIEWS, "sampled", "partner")
STEPS, PAIRS = 512, 32
SETS = (12, 14, 16, 18, 20, 26, 28, 30, 32, 34, 38)


def require(ok, *details):
    if not ok:
        raise ValueError(*details)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def plan():
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL, "study plan changed")
    for name, expected in SOURCE.items():
        path = ROOT / "probefork/data" / f"{name}.tsv.gz"
        require(digest(path) == expected, "population changed", name)


class Population(NamedTuple):
    ids: np.ndarray  # zero-based row in the corresponding compressed support file
    weights: np.ndarray  # ordered-pair multiplicities
    bits: np.ndarray  # pair-major, arm-minor, then name, test


def population(n):
    require(type(n) is int and n in SETS, "unplanned size")
    menus = []
    if n <= 20:
        with gzopen(ROOT / "probefork/data/strict.tsv.gz", "rb") as f:
            for i, line in enumerate(f):
                if line.split(None, 1)[0] != str(n).encode():
                    continue
                _, w, x, y = map(int, line.split())
                menus.append((i, w, _decode(5, x), _decode(5, y)))
    elif n < 38:
        for i, (size, w, *cols) in enumerate(_named_records()):
            if n == size:
                a, b = Table(n, cols[:-2]), Table(n, (*cols[:-3], cols[-2]))
                menus.append((i, w, a, b))
    else:
        menus.append((0, 1, *seed_pair("different-starts")))
    ids, weights, pairs = [], [], []
    for i, w, a, b in menus:
        require(a.n == b.n == n and w > 0 and len(a.blocks) == len(b.blocks) == n, "support")
        require(a.columns[:-1] == b.columns[:-1] and a.columns[-1] != b.columns[-1], "alignment")
        ids.append(i)
        weights.append(w)
        pairs.extend((a.rows(), b.rows()))
    if n == 16:
        require(len(ids) == 1560 and sum(weights) == 161280, "training population")
    return Population(np.array(ids, np.int32), np.array(weights, np.int64),
                      np.array(pairs, np.uint8))


class Counts(NamedTuple):
    # Axes are case, j, b, a, c, final test, final reading. j,a are prospective.
    n: np.ndarray  # through the first two readings
    h: np.ndarray  # sum of singleton counts over possible third tests
    sizes: np.ndarray  # through all three readings


def project(bits):
    """Compute all fixed triples at once. No adaptive action is chosen here."""
    require(isinstance(bits, np.ndarray) and bits.dtype == np.uint8 and bits.ndim == 3
            and len(bits) and bits.max() <= 1, "expected a binary prediction tensor")
    batch, rows, m = bits.shape
    require(3 <= m <= 12 and 2 <= rows <= 1024, "supported dimensions")
    words = bits @ (1 << np.arange(m))
    require((np.diff(np.sort(words, axis=1), axis=1) > 0).all(), "need distinct complete words")
    lit = (bits.transpose(0, 2, 1)[:, :, None, :] == np.arange(2)[None, None, :, None])
    cells = lit[:, :, :, None, None, :] & lit[:, None, None, :, :, :]
    n = cells.sum(-1, dtype=np.int16)
    positive = np.einsum("dixjyr,drk->dixjyk", cells, bits, dtype=np.int16)
    sizes = np.stack([n[..., None] - positive, positive], axis=-1)
    i = np.arange(m)
    distinct = i[:, None] != i
    valid = (distinct[:, :, None] & distinct[:, None, :] & distinct)
    pay = (sizes == 1).sum(-1, dtype=np.int16)
    h = (pay * valid[None, :, None, :, None, :]).sum(-1, dtype=np.int16)
    require(n.shape == h.shape == (batch, m, 2, m, 2), "cell axes")
    require((n.sum((2, 4)) == rows).all() and (sizes.sum(-1) == n[..., None]).all(), "mass")
    return Counts(n, h, sizes)


def evidence(counts):
    """Return the root encodings before any learning. Use exact numerators for comparisons."""
    n, h, _ = counts
    total = h.sum((2, 4), keepdims=True)
    by_first = h.sum(4, keepdims=True)
    by_second = h.sum(2, keepdims=True)
    return n, h, by_first, by_second, total


def equality(counts):
    def same(x):
        return (x[::2] == x[1::2]).reshape(len(x)//2, -1).all(1)

    n, h, one, two, total = evidence(counts)
    paired = same(n) & same(total)
    require(paired.all(), "the Total view distinguishes a pair")
    return dict(total=paired, marginal=paired & same(one) & same(two), joint=paired & same(h))


def draws(seed, weights, steps=STEPS):
    """List all exogenous random inputs before any policy interaction."""
    require(type(seed) is int and seed in (*SEEDS, 233), "unknown seed")
    require(steps == STEPS or (seed == 233 and 1 <= steps <= STEPS), "update count")
    rng = np.random.default_rng(8100000 + seed)
    rank = rng.integers(0, int(weights.sum()), size=(steps, PAIRS))
    ids = np.searchsorted(np.cumsum(weights), rank, side="right")
    rows = rng.integers(0, 16, size=rank.shape)
    noise = rng.gumbel(size=(steps, 2*PAIRS, 3, 5))
    return ids, rows, noise
