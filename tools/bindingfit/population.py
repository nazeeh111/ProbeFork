"""Derive the study inputs from complete binary words and intersections of cylinders."""

from __future__ import annotations

from dataclasses import dataclass
from gzip import open as gzopen
from hashlib import sha256
from itertools import combinations

import numpy as np

from . import DESIGN, PLAN, PROJECTION, STRICT, digest, require


def project(rows):
    """Read n-bit candidate words in the common order of the old tests, then bit 4."""
    require(rows.shape == (1560, 2), "wrong number of training pairs")
    ordering = np.arange(32, dtype=np.uint32).reshape(2, 16).T.ravel()
    ids = (rows[..., None] >> ordering) & 1
    require(np.all(ids.sum(-1) == 16), "wrong training support size")
    result = np.tile(ordering, (3120, 1))[ids.reshape(-1, 32).astype(bool)].reshape(3120, 16)
    require(np.all((result[::2] & 15) == (result[1::2] & 15)), "old readings disagree")
    require(np.all((result[::2] ^ result[1::2]).any(1)), "no intervention")
    return result.astype("u1")


def training():
    """Do not use the archive of optimal values, or decode any held-out system."""
    require(digest(DESIGN / "PROTOCOL.md") == PLAN, "protocol changed")
    require(digest(STRICT) == PROJECTION, "changed five-test census")
    with gzopen(STRICT, "rb") as records:
        data = [tuple(map(int, line.split()[1:])) for line in records if line.split(None, 1)[0] == b"16"]
    weights, a, b = np.asarray(data, dtype=np.uint32).T
    require(len(weights) == 1560 and np.all(weights > 0) and weights.sum() == 161280, "weights")
    return weights, project(np.stack([a, b], axis=1))


@dataclass
class Counts:
    """Cell axes are alternate (test, reading), with the arm index first."""

    words: np.ndarray
    readings: np.ndarray
    one: np.ndarray
    two: np.ndarray
    three: np.ndarray
    h: np.ndarray

    @property
    def width(self):
        return self.one.shape[1]

    @property
    def n(self):
        return self.words.shape[1]


def project_counts(words, width=5):
    """Multiply each support indicator by the incidence matrix of all three-bit cylinders.

    Repeated indices are retained in the projection array only. Selection masks
    suppress tests that would fail to split. H counts only distinct completions.
    """
    require(words.ndim == 2 and words.shape[1] >= 2 and 3 <= width <= 6, "table shape")
    require(np.issubdtype(words.dtype, np.integer) and words.min() >= 0
            and words.max() < 2**width, "binary alphabet")
    require(np.all(np.diff(np.sort(words, axis=1), axis=1) > 0), "repeated full words")
    count = len(words)
    positions = np.arange(width, dtype=np.uint8)
    values = np.arange(2**width, dtype=np.uint8)
    answers = (values[:, None] >> positions) & 1
    literals = (answers[..., None] == np.array([0, 1])).reshape(len(values), -1)
    two = literals[:, :, None] & literals[:, None, :]
    three = two[..., None] & literals[:, None, None, :]
    supports = np.zeros((count, len(values)), dtype=np.uint8)
    supports[np.arange(count)[:, None], words] = 1
    counts = supports @ three.reshape(len(values), -1).astype(np.uint8)
    counts = counts.reshape(count, width, 2, width, 2, width, 2)
    pairs = counts[..., 0, :].sum(-1, dtype=np.uint8)
    singles = pairs[..., 0, :].sum(-1, dtype=np.uint8)
    distinct = (positions[:, None] != positions[None, :])
    triples = distinct[..., None] & distinct[:, None, :] & distinct[None, :, :]
    winning = (counts == 1).sum(-1, dtype=np.uint8)
    h = (winning * triples[:, None, :, None, :]).sum(-1, dtype=np.uint8)
    require(np.all(counts.sum(-1) == pairs[..., None]), "third partition")
    require(np.all(pairs.sum(-1) == singles[..., None]), "second partition")
    require(np.all(singles.sum(-1) == words.shape[1]), "first partition")
    require(np.all(h <= 2*(width-2)), "binary certificates")
    return Counts(words, answers[words], singles, pairs, counts, h)


def audit(weights, panels):
    """Verify profile, count and named-exposure conditions before using the bank."""
    m, n = panels.width, panels.n
    require((m, n) == (5, 16), "training shape")
    for q in range(1, m+1):
        for tests in combinations(range(m), q):
            projection = panels.words & sum(1 << j for j in tests)
            hist = np.zeros((len(panels.words), 32), dtype=np.uint8)
            np.add.at(hist, (np.arange(len(hist))[:, None], projection), 1)
            if q <= 2:
                require(np.array_equal(hist[::2], hist[1::2]), "labeled laws", tests)
            hist.sort(axis=1)
            require(np.array_equal(hist[::2], hist[1::2]), "profiles", tests)
    h = panels.h
    sizes = panels.two
    require(np.array_equal(sizes[::2], sizes[1::2]), "pair counts")
    sums = h.sum(axis=(2, 4))
    require(np.array_equal(sums[::2], sums[1::2]), "unmatched witness multiplicity")
    margins = h.sum(-1)
    differences = {}
    for name, arr in (("total", sums), ("marginal", margins), ("joint", h)):
        unequal = (arr[::2] != arr[1::2]).reshape(len(weights), -1).any(1)
        differences[name] = [int(unequal.sum()), int(weights[unequal].sum())]
    require(differences["total"] == [0, 0], "total control switched")
    # The necessary condition for a singleton with three coordinates left.
    require(np.all(h[sizes > 5] == 0), "impossible completion")
    upper = np.where(sizes <= 2, sizes, h > 0)
    # At depth two, the maximum over final singleton counts must agree
    # with the H formula, including already solved and impossible cells.
    for j, k in combinations(range(m), 2):
        achieved = (panels.three[:, j, :, k] == 1).sum(-1).max(-1)
        require(np.array_equal(achieved, upper[:, j, :, k]), "last purchase", j, k)
    return {
        "representatives": len(weights),
        "ordered_pairs": int(weights.sum()),
        "training_cells": int(len(sizes)*m*(m-1)*4),
        "arms_differ": differences,
        "word_order_sha256": sha256(panels.words.tobytes()).hexdigest(),
        "cell_mass_sha256": sha256(sizes.tobytes()).hexdigest(),
        "H_sha256": sha256(h.tobytes()).hexdigest(),
    }


if __name__ == "__main__":
    import json

    weights, words = training()
    print(json.dumps(audit(weights, project_counts(words)), indent=2, sort_keys=True))
