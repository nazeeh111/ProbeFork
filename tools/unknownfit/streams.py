"""Generate all exogenous choices and action noise from raw PCG64 words."""

from __future__ import annotations

from hashlib import sha256
from math import log

import numpy as np

from . import SEEDS, require


def ranks(rng, n, bits):
    """Power-of-two supports only. Split each word into its low and high halves."""
    words = rng.random_raw(n//2)
    halves = np.empty(n, dtype=np.uint32)
    halves[::2] = words & 0xffffffff
    halves[1::2] = words >> 32
    return (halves >> (32-bits)).astype(np.int64)


def schedule(seed):
    require(seed in SEEDS or seed == 257, "seed")
    steps, width = (8, 6) if seed == 257 else (384, 10)
    rng = np.random.PCG64(20000000 + seed)
    n = steps*32
    systems = ranks(rng, n, width).reshape(steps, 32)
    names = ranks(rng, n, 4).reshape(steps, 32)
    fractions = (rng.random_raw(42*n) >> 11).astype(np.float64) * 2.0**-53
    require(fractions.min() > 0, "zero Gumbel input")
    noise = np.fromiter((-log(-log(1.0-u)) for u in fractions.tolist()), dtype=np.float64,
                        count=42*n)
    return systems, names, noise.reshape(steps, 32, 2, 3, 7)


def draw_arrays(stream):
    return {
        "systems": stream[0], "names": stream[1],
        "gumbel": np.frombuffer(sha256(stream[2].tobytes()).digest(), dtype=np.uint8),
    }
