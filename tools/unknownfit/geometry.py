"""Represent a public history by its set of observations and a 32-bit world mask."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import require

TESTS = range(7)
WORLD = (1 << 32)-1


def states(depth):
    """Ordering of the 1, 14, 84 and 280 consistent sets of literals."""
    return tuple(tuple((test, (code >> k) & 1) for k, test in enumerate(subset))
                 for subset in combinations(TESTS, depth) for code in range(2**depth))


LEVELS = tuple(states(depth) for depth in range(4))
INDEX = tuple({state: i for i, state in enumerate(level)} for level in LEVELS)


def transitions(depth):
    layer = LEVELS[depth]
    dest = np.zeros((len(layer), 7, 2), dtype=np.int64)
    for i, history in enumerate(layer):
        for test in TESTS:
            if any(test == selected for selected, _ in history):
                continue
            for bit in (0, 1):
                dest[i, test, bit] = INDEX[depth+1][tuple(sorted((*history, (test, bit))))]
    return dest


CHILDREN = tuple(transitions(d) for d in range(3))


@dataclass
class Geometry:
    words: np.ndarray
    live: np.ndarray
    counts: np.ndarray
    minority: np.ndarray

    def encode(self, masked):
        a, b, distinct, classes = self.counts.transpose(2, 0, 1)
        worlds = a+b
        names = worlds - (a*b)/16. if masked else distinct
        split = self.minority > 0
        balance = (2*self.minority) / np.maximum(worlds[..., None], 1)
        features = np.empty((*worlds.shape, 13), dtype=np.float64)
        for k, z in enumerate((worlds, names, classes, np.minimum(a, b), np.maximum(a, b))):
            features[..., 2*k] = z / 32
            features[..., 2*k+1] = 1/(1+z)
        features[..., 10] = split.mean(-1)
        features[..., 11] = balance.mean(-1)
        features[..., 12] = balance.max(-1)
        credits = np.stack([(distinct == 1)*worlds, (a == 1)*1 + (b == 1)*1,
                            (classes == 1)*worlds], axis=-1)
        return features, split, credits.astype(np.float64)


def geometry(pairs):
    """Intersect literal masks and count specimens by union of the two 16-bit halves."""
    matrices = np.asarray(pairs)
    require(matrices.ndim == 3 and matrices.shape[1:] == (2, 7), "training panel shape")
    require(matrices.min() >= 0 and matrices.max() < (1 << 16), "binary panel")
    left, right = matrices.astype(np.uint32).transpose(1, 0, 2)
    columns = left + (right << np.uint32(16))
    words = np.zeros((len(columns), 32), dtype=np.uint8)
    for test in TESTS:
        reading = ((columns[:, test, None] >> np.arange(32, dtype=np.uint32)) & 1)
        words |= reading.astype("u1") << test
    # A complete response class is either all present or all absent. Select
    # one representative world per distinct full response for a popcount.
    reps = []
    for row in words.tolist():
        representatives = {w: k for k, w in enumerate(row)}
        reps.append(sum(1 << k for k in representatives.values()))
    classes = np.array(reps, dtype=np.uint32)[:, None]
    live = np.full((len(columns), sum(map(len, LEVELS))), WORLD, dtype=np.uint32)
    for i, history in enumerate(h for layer in LEVELS for h in layer):
        for test, answer in history:
            bit = columns[:, test]
            live[:, i] &= bit if answer else ~bit
    lower = live & 65535
    upper = live >> np.uint32(16)
    counts = np.stack([np.bitwise_count(mask) for mask in
                       (lower, upper, lower | upper, live & classes)], -1).astype(np.int16)
    ones = np.bitwise_count(live[..., None] & columns[:, None, :])
    minority = np.minimum(ones, np.bitwise_count(live)[..., None]-ones)
    require(np.array_equal(minority.any(-1), counts[..., 3] > 1), "complete class stop")
    require(np.array_equal(counts[..., 2] == 0, live == 0), "empty set")
    return Geometry(words, live, counts, minority)


def levels(bank):
    return np.split(bank, (1, 15, 99), axis=1)
