"""Independent NumPy inference with a canonical representation of follow-up tests."""

import numpy as np

from tools.bindingreplay.inference import Later, cell_features, distinct, head, hidden, selections
from tools.bindingreplay.run import rounded

from . import CHUNKS, actors, require


class Openings:
    def __init__(self, g):
        t = g.m - 2
        counts, h = g.count, g.h
        features, codes = distinct(
            *np.broadcast_arrays(
                counts,
                h,
                h.sum(-1, keepdims=True),
                h.sum(-2, keepdims=True),
                h.sum((-1, -2), keepdims=True),
            )
        )
        n, w, left, right, total = features.astype(np.float64)
        self.points = np.column_stack(
            (cell_features(n, w, t), left / (4 * t), right / (4 * t), total / (8 * t))
        )
        # First remove the arbitrary ordering of the two possible answers of a
        # second test. Its action score and embedding are both functions of
        # this unordered pair.
        pair = np.sort(codes, axis=-1)
        self.answers, ids = np.unique(pair.reshape(-1, 2), axis=0, return_inverse=True)
        legal = (n[self.answers] > 0).all(axis=1)
        follow = ids.reshape(*pair.shape[:-1])
        self.all_codes = follow.swapaxes(2, 3)
        # Each next-test descriptor is paired with the SAME test below the
        # other opening answer. Sorting independently would destroy this link.
        count = len(self.answers)
        matches = follow[:, ~np.eye(g.m, dtype=bool)].reshape(g.arms, g.m, g.m - 1, 2)
        encoded = matches * count + matches[..., ::-1]
        order = np.sort(encoded.swapaxes(2, 3), axis=-1)
        unique, inverse = np.unique(order.reshape(-1, g.m - 1), axis=0, return_inverse=True)
        self.own, self.alternate = divmod(unique, count)
        self.lookup = inverse.reshape(g.arms, g.m, 2)
        self.allowed = legal[self.own]
        self.empty = ~self.allowed.any(axis=1, keepdims=True)
        self.available = self.allowed | self.empty
        self.root = (counts.sum(axis=-1)[:, :, 0] > 0).all(axis=-1)
        require(self.root.all(), "constant first test")

    def prepare(self, params, middle):
        cells = hidden(self.points, params, "cell")
        actions = hidden(cells[self.answers].sum(axis=1), params, "follow")
        score = head(self.points[:, :4], params, "middle")[self.answers].sum(axis=1)
        require(
            np.array_equal(rounded(score[self.all_codes]), rounded(middle)),
            "second-decision scores differ from prospective inputs",
        )
        return actions[self.own], score

    def pool(self, messages, score, mode):
        if mode == "max":
            return messages.max(axis=1)
        mean = messages.mean(axis=1)
        if mode == "mean":
            return mean
        if mode == "eligible":
            weights = self.available
        else:
            require(mode in ("next", "opposite"), "unknown variant")
            ids = self.own if mode == "next" else self.alternate
            logits = np.where(self.available, score[ids], -np.inf)
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        avg = (weights[..., None] * messages).sum(axis=1) / weights.sum(axis=1, keepdims=True)
        return np.where(self.empty, mean, avg)

    def choose(self, params, prepared, mode):
        pooled = self.pool(*prepared, mode)
        branches = head(pooled, params, "opening")
        raw = branches[self.lookup].sum(axis=-1)
        units = rounded(raw)
        require(np.abs(units).max() < 2**31, "out of range logit")
        return units.astype(np.int32), selections(raw, self.root)


def predictions(chunk, seeds, states):
    # Pilot cases are restricted to the pinned training slice.
    if tuple(seeds) == (233,):
        require(
            chunk.key == "pilot" and chunk.cases.n == 16 and chunk.cases.m == 5,
            "outside pilot data",
        )
    else:
        require(chunk.key in CHUNKS, "unknown population")
    g = chunk.cases
    opening = Openings(g)
    later = Later(g)
    labels = actors(seeds)
    k = len(labels)
    d, m = g.arms, g.m
    result = {
        "first": np.empty((k, d, m), np.int32),
        "fmax": np.empty((k, d), np.uint8),
        "smax": np.empty((k, d, m, 2), np.uint8),
        "emax": np.empty((k, d, m, 2, m, 2), np.uint8),
    }
    by_agent = {}
    for i, label in enumerate(labels):
        mode, s, pool = label.split(":")
        by_agent.setdefault((mode, int(s)), []).append((i, pool))
    require(set(by_agent) == set(states), "network roster")
    for key, uses in by_agent.items():
        p = states[key]
        second, final, middle, _ = later.predict(p)
        inputs = opening.prepare(p, middle)
        for i, pool in uses:
            result["first"][i], result["fmax"][i] = opening.choose(p, inputs, pool)
            result["smax"][i] = second
            result["emax"][i] = final.swapaxes(2, 3)
    return result
