"""NumPy inference using sorted multisets of integer cell descriptors.

Equal descriptors are evaluated once. The final head is evaluated on
answer sizes, the middle head on (size, ticket count), and the opening
on a hierarchy of multisets. No PyTorch or model source is imported.
"""

from pathlib import Path

import numpy as np

from . import digest, require

MODES = ("initial", "joint", "marginal", "total", "sampled", "partner")
VIEWS = ("joint", "marginal", "total")
LAYERS = {
    "cell": (12, 7),
    "follow": (12, 12),
    "opening.0": (12, 12),
    "opening.2": (1, 12),
    "middle.0": (12, 4),
    "middle.2": (1, 12),
    "end.0": (12, 2),
    "end.2": (1, 12),
}
SHAPES = {key + ".weight": shape for key, shape in LAYERS.items()}
SHAPES.update({key + ".bias": (out,) for key, (out, _) in LAYERS.items() if out > 1})


def parameters(tensors):
    require(set(tensors) == set(SHAPES), "parameter roster")
    for k, expected in SHAPES.items():
        a = tensors[k]
        require(
            a.dtype == np.float64 and a.shape == expected and np.isfinite(a).all(), "bad tensor", k
        )


def read_model(folder: Path, mode, seed):
    path = folder / "fit" / f"{mode}-{seed}.npz"
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate tensor")
        params = dict(z.items())
    parameters(params)
    return params, digest(path)


def hidden(x, p, name):
    z = x @ p[name + ".weight"].T + p[name + ".bias"]
    return z / (1 + np.exp(-z))


def head(x, p, name):
    return hidden(x, p, name + ".0") @ p[name + ".2.weight"][0]


def size_features(n):
    return np.column_stack((n / (n + 1), n / (n + 4)))


def cell_features(n, h, t):
    return np.column_stack((size_features(n), h / (h + 1), h / (2 * t)))


def distinct(*args):
    """Group small nonnegative integers rather than formatted floats."""
    shape = args[0].shape
    matrix = np.column_stack([v.ravel() for v in args])
    values, ids = np.unique(matrix, axis=0, return_inverse=True)
    return values.T, ids.reshape(shape)


def selections(scores, legal):
    """One bit per tied maximizer, with zero at padded or terminal states."""
    require(np.isfinite(scores[legal]).all(), "nonfinite logit")
    micro = np.rint(1_000_000 * scores)
    high = np.where(legal, micro, -np.inf).max(axis=-1, keepdims=True)
    powers = 1 << np.arange(scores.shape[-1], dtype=np.uint16)
    return (((micro == high) & legal) @ powers).astype(np.uint8)


class Opening:
    """A canonical root representation independent of orientation and row names."""

    def __init__(self, menus, view):
        require(view in VIEWS, "unknown view")
        a, m = menus.arms, menus.m
        slots = m - 2
        # Form all first-stage branches. Each branch pools over m-1
        # possible following indices, and each index over two readings.
        distinct_tests = ~np.eye(m, dtype=bool)
        sizes = menus.count[:, distinct_tests].reshape(a, m, m - 1, 2, 2)
        h = menus.h[:, distinct_tests].reshape(sizes.shape)
        credit = h if view == "joint" else np.zeros_like(h)
        pool = sizes if view == "total" else h
        first, second, total = np.broadcast_arrays(
            pool.sum(axis=4, keepdims=True),
            pool.sum(axis=3, keepdims=True),
            h.sum(axis=(3, 4), keepdims=True),
        )
        raw, code = distinct(sizes, credit, first, second, total)
        n, w, left, right, overall = raw.astype(np.float64)
        if view != "joint":
            w = n * overall / menus.n
        if view == "total":
            left = left * overall / menus.n
            right = right * overall / menus.n
        self.points = np.column_stack(
            (
                cell_features(n, w, slots),
                left / (4 * slots),
                right / (4 * slots),
                overall / (8 * slots),
            )
        )
        # The policy sums over both readings before the next nonlinear
        # transform. Compute each unique unordered pair just once.
        pair = np.sort(code, axis=-1)
        self.follow, cells = distinct(pair[..., 0], pair[..., 1])
        self.follow = self.follow.T
        # Canonical order removes summation-order dependence on test labels.
        groups = np.sort(cells.swapaxes(2, 3), axis=-1)
        self.branches, lookup = np.unique(groups.reshape(-1, m - 1), axis=0, return_inverse=True)
        self.lookup = lookup.reshape(a, m, 2)
        self.legal = np.all(sizes[:, :, 0].sum(axis=-1) > 0, axis=-1)
        require(self.legal.all(), "constant root")
        if view == "total":
            require(
                np.array_equal(self.lookup[::2], self.lookup[1::2]), "unlinked root depends on arm"
            )

    def predict(self, p):
        phi = hidden(self.points, p, "cell")
        messages = hidden(phi[self.follow].sum(axis=1), p, "follow")
        out = head(messages[self.branches].mean(axis=1), p, "opening")
        raw = out[self.lookup].sum(axis=2)
        return selections(raw, self.legal), raw


class Later:
    """Aggregate h=2 and h=1 action masks once per network, across views."""

    def __init__(self, menus):
        count, h = menus.count, menus.h
        features, self.mid = distinct(count, h)
        self.points = cell_features(*features.astype(np.float64), menus.m - 2)
        self.mid_valid = (count > 0).all(axis=4).swapaxes(2, 3)
        # Reuse all values achievable for a pair of final branch sizes.
        lo, hi = menus.ones, menus.count[..., None] - menus.ones
        self.final_valid = (lo > 0) & (hi > 0)
        self.outcomes, self.last = distinct(np.minimum(lo, hi), np.maximum(lo, hi))
        self.basis = size_features(np.arange(menus.n + 1, dtype=np.float64))

    def predict(self, p):
        mid = head(self.points, p, "middle")[self.mid]
        mid = mid.sum(axis=4).swapaxes(2, 3)  # case, j, b, a
        one = head(self.basis, p, "end")
        end = np.add.outer(one, one)
        second = selections(mid, self.mid_valid)
        paired = end[self.outcomes[0], self.outcomes[1]]
        final = selections(paired[self.last], self.final_valid)
        return second, final, mid, end


def materialize(menus):
    """Cache immutable question banks, independent of all fits."""
    return {v: Opening(menus, v) for v in VIEWS}, Later(menus)
