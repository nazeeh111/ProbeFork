"""Priority reconstruction and exact sensitivity to a common permutation."""

from functools import cache
from itertools import permutations

import numpy as np

from tools.unknownreplay.grid import NEXT, priority_map

from . import METHODS, require
from .analysis import PRIMARY


def priority_stream():
    """Check the NumPy permutations with Fisher-Yates on raw PCG64 words."""
    rng = np.random.PCG64(260091)
    reference = np.random.default_rng(260091)

    def stream():
        while True:
            value = int(rng.random_raw())
            yield value & 0xFFFFFFFF
            yield value >> 32

    digits = stream()
    while True:
        p = list(range(7))
        for high in range(6, 0, -1):
            mask = (1 << high.bit_length()) - 1
            k = next(digits) & mask
            while k > high:
                k = next(digits) & mask
            p[high], p[k] = p[k], p[high]
        require(reference.permutation(7).tolist() == p, "priority mismatch")
        yield p


@cache
def priorities():
    orders = np.array(list(permutations(range(7))), np.int8)
    return priority_map(orders)


def counts(pay, choices):
    """Simultaneously price all 5,040 orders for one arrangement and model."""
    winner = priorities()
    idx = np.arange(len(winner))

    def visit(address, depth):
        if depth == 3:
            return pay[address]
        j = winner[idx, choices[address]]
        if j.max() < 0:
            return pay[address]
        a, b = NEXT[address, j.clip(min=0)].T
        return np.where(j < 0, pay[address], visit(a, depth + 1) + visit(b, depth + 1))

    return visit(np.zeros(len(winner), int), 0)


def sensitivity(g, masks, groups, lo, hi):
    """Hold one priority order common to the two arrangements, all seeds and all methods."""
    runs, size = groups["plan"].shape
    index = {k: slice(METHODS.index(k), None, len(METHODS)) for k in METHODS}
    rows, changes = {}, {}
    for left, right in PRIMARY:
        observed = int((groups[left] - groups[right]).sum())
        rows[left + "-" + right] = [observed, observed, observed * 5040, observed, 0]
        changes[left + "-" + right] = {}
    stop = (g.w * (g.specimens == 1)).astype(np.int16)
    relevant = {m for pair in PRIMARY for m in pair if m != "shared"}
    for i in range(size):
        positions = slice(2 * i, 2 * i + 2)
        if not any(np.any(lo[index[m], positions] != hi[index[m], positions]) for m in relevant):
            continue
        shifts = {"shared": 0}
        for mode in relevant:
            picks = index[mode]
            lower = lo[picks, positions]
            higher = hi[picks, positions]
            baseline = lower.sum(1) - groups[mode][:, i]
            varying = np.repeat(baseline[:, None], 5040, axis=1).astype(np.int32)
            for seed, side in np.argwhere(lower != higher):
                j = 2 * i + side
                scores = counts(stop[j], masks[picks, j][seed])
                require(
                    lower[seed, side] <= scores.min() <= scores.max() <= higher[seed, side],
                    "priority outside envelope",
                )
                varying[seed] += scores - lower[seed, side]
            shifts[mode] = varying
        for left, right in PRIMARY:
            vectors = shifts[left] - shifts[right]
            require((vectors == 0).all(0).any(), "observed priority absent")
            if vectors.any():
                changes[left + "-" + right][i] = np.unique(vectors, axis=1)
            delta = vectors.sum(0)
            row = rows[left + "-" + right]
            row[1] += int(delta.min())
            row[2] += int(delta.sum())
            row[3] += int(delta.max())
            row[4] += int(delta.min() != delta.max())
    return dict(trials=64 * runs * size, contrasts=rows), changes
