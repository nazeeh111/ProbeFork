"""Regenerate all bounded ranks and Gumbel draws from raw PCG64 integers."""

from __future__ import annotations

from hashlib import sha256
from math import log

import numpy as np

from . import SEEDS, require


def lanes(rng):
    while True:
        chunk = int(rng.random_raw())
        yield chunk & 0xFFFFFFFF
        yield chunk >> 32


def next_ranks(stream, upper, n):
    """Draw n bounded tickets, keeping the high lane for the next call."""
    threshold = (1 << 32) % upper
    out = []
    while len(out) < n:
        p = next(stream) * upper
        if (p & 0xFFFFFFFF) >= threshold:
            out.append(p >> 32)
    return np.array(out, dtype=np.int64)


def sample(rng, n):
    """Invert a Gumbel CDF at a uniform fraction with 53 bits of precision."""
    uniforms = (rng.random_raw(n) >> 11).astype(np.float64) * 2.0**-53
    require(uniforms.min() > 0, "unexpected zero uniform")
    return np.fromiter((-log(-log(1.0 - u)) for u in uniforms.tolist()), dtype=np.float64, count=n)


def schedule(seed, weights, updates=512):
    require(seed in (*SEEDS, 233) and 1 <= updates <= 512, "stream parameters")
    rng = np.random.PCG64(8100000 + seed)
    halves = lanes(rng)
    bag = np.repeat(np.arange(1560, dtype=np.int64), weights.astype(np.int64))
    require(len(bag) == 161280, "bad population weight")
    size = 32*updates
    pairs = bag[next_ranks(halves, len(bag), size)].reshape(updates, 32)
    rows = next_ranks(halves, 16, size).reshape(updates, 32)
    gumbels = sample(rng, 30*size).reshape(updates, 64, 3, 5)
    return pairs, rows, gumbels


def pins(stream):
    return {k: sha256(v.tobytes()).hexdigest() for k, v in zip(
        ("representatives", "names", "gumbels"), stream, strict=True
    )}
