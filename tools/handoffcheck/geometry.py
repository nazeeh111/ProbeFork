"""Reachable public information sets, split statistics and fixed plans."""

from itertools import combinations

import numpy as np

from . import FULL, require

ROWS = np.arange(16, dtype="u4")
BITS = np.uint32(1) << ROWS
TESTS = np.arange(7, dtype="u4")


def count(value):
    return np.bitwise_count(value).astype("i4")


class Menus:
    def __init__(self, columns):
        self.cols = np.asarray(columns, dtype="u4")
        self.words = (((self.cols[:, None] >> ROWS[:, None]) & 1) << TESTS).sum(2, dtype="u4")
        self.distance = np.bitwise_count(self.words[:, :, None] ^ self.words[:, None, :])
        self.cell = ((self.distance == 0) * BITS).sum(2, dtype="u4")
        self.sizes = count(self.cell)
        self.reps = (((self.cell & (BITS - 1)) == 0) * BITS).sum(1, dtype="u4")

    def fixed(self, budget):
        """A row succeeds iff no distinct full word has its chosen projection."""
        subsets = [sum(1 << j for j in tests) for tests in combinations(range(7), budget)]
        diff = self.words[:, :, None] ^ self.words[:, None, :]
        counts = np.stack([~((diff != 0) & ((diff & sub) == 0)).any(2) for sub in subsets])
        winners = counts.sum(2)
        return winners.max(0), np.asarray(subsets)[winners.argmax(0)]


class Layer:
    """One remaining budget. Histories merge only within a menu and survivor set."""

    def __init__(self, menus, keys):
        self.owner = keys >> 16
        self.live = keys & FULL
        self.anchor = self.live & menus.reps[self.owner]
        self.w = count(self.live)
        self.k = count(self.anchor)
        self.cert = self.w * (self.k == 1)
        cols = menus.cols[self.owner]
        ones = cols & self.live[:, None]
        self.cuts = np.minimum(ones, self.live[:, None] ^ ones)
        self.valid = self.cuts != 0
        self.left = count(cols & self.anchor[:, None])
        self.class_balance = np.minimum(self.left, self.k[:, None] - self.left)
        mass = count(ones)
        self.balance = np.minimum(mass, self.w[:, None] - mass)
        self.sq = (((self.live[:, None] & BITS) != 0) * menus.sizes[self.owner]).sum(1)
        self.uncut = self.w * (self.w**2 - self.sq)

    def expand(self, menus):
        yes = self.live[:, None] & menus.cols[self.owner]
        a = self.valid.nonzero()
        no = self.live[a[0]] ^ yes[a]
        keys = (self.owner[a[0], None] << 16) | np.column_stack((no, yes[a]))
        children, inverse = np.unique(keys, return_inverse=True)
        self.next = np.zeros((*self.valid.shape, 2), dtype="i4")
        self.next[a] = inverse.reshape(-1, 2)
        return Layer(menus, children)

    def features(self, menus, h):
        """Sixteen features for the child after a purchase with h tests available."""
        k, w = self.k, self.w
        sizes = menus.sizes[self.owner]
        reps = (self.anchor[:, None] & BITS) != 0
        out = np.zeros((len(w), 16), dtype="<f4")
        out[:, 0] = w / 16
        out[:, 1] = k / 16
        out[:, 2] = k / (k + 2 ** (h - 1))
        out[:, 3] = self.sq / w**2
        out[:, 4] = (reps & (sizes == 1)).sum(1) / k
        for j, (bal, scale) in enumerate(((self.balance, w), (self.class_balance, k))):
            out[:, j + 5] = 2 * bal.max(1) / scale
            out[:, j + 7] = 2 * bal.sum(1) / (7 * scale)
        out[:, 9] = self.valid.sum(1) / 7
        out[:, 10] = (np.diff(np.sort(self.cuts, axis=1), axis=1, prepend=0) != 0).sum(1) / 7
        active = np.flatnonzero(k > 1)
        # Compare distinct complete words. Weight the last two row statistics
        # by multiplicity, even for a class that can never be identified.
        for start in range(0, len(active), 4096):
            i = active[start : start + 4096]
            r = reps[i]
            d = menus.distance[self.owner[i]]
            pairs = r[:, :, None] & r[:, None, :] & (d > 0)
            total = k[i] * (k[i] - 1)
            for j in (1, 2):
                out[i, 10 + j] = (pairs & (d == j)).sum((1, 2)) / total
            weight = r * sizes[i]
            nearest = np.where(pairs, d, 8).min(2)
            out[i, 13] = (nearest * weight).sum(1) / (7 * w[i])
            yes = (menus.words[self.owner[i], :, None] >> TESTS) & 1
            left = self.left[i, None]
            smallest = np.where(yes, left, k[i, None, None] - left).min(2)
            out[i, 14] = ((smallest == 1) * weight).sum(1) / w[i]
            out[i, 15] = (smallest * r).max(1) / k[i]
        return out


def histories(menus, budget, bank):
    """Recompute every eligible action vector and prove exact equality of the banks."""
    require(
        bank.dtype == np.dtype("<f4") and bank.ndim == 2 and bank.shape[1] == 34, "feature shape"
    )
    raw = np.ascontiguousarray(bank).view("V136").ravel()
    require(np.array_equal(np.unique(raw), raw), "wrong float32 byte order or duplicate")
    seen = np.zeros(len(raw), dtype=bool)
    keys = (np.arange(len(menus.cols), dtype="u4") << 16) | FULL
    layers = [Layer(menus, keys)]
    for h in range(budget, 0, -1):
        parent = layers[-1]
        child = parent.expand(menus)
        layers.append(child)
        side = child.features(menus, h)
        # Compare rounded float tuples numerically before interleaving them.
        order = np.lexsort(side.T[::-1])
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        a, b = parent.next[parent.valid].T
        swap = rank[a] > rank[b]
        rows = np.empty((len(a), 34), dtype="<f4")
        rows[:, :32:2] = side[np.where(swap, b, a)]
        rows[:, 1:32:2] = side[np.where(swap, a, b)]
        rows[:, 32:] = (h / 8, 7 / 25)
        words = rows.view("V136").ravel()
        ids = np.searchsorted(raw, words)
        require(
            (ids < len(raw)).all() and np.array_equal(raw[ids], words),
            f"missing action vector with {h} purchases left",
        )
        seen[ids] = True
        parent.index = np.zeros(parent.valid.shape, dtype="i4")
        parent.index[parent.valid] = ids
    require(seen.all(), "feature bank includes unobserved vectors")
    return layers
