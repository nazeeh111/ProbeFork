"""All public histories as intersections of observed response bits."""

from itertools import combinations
import numpy as np

from . import require


def histories():
    # Keyed by disjoint sets of negative and positive answers, independent of order.
    states = []
    for depth in range(4):
        for js in combinations(range(7), depth):
            for answer in range(1 << depth):
                states.append(tuple((j, (answer >> i) & 1) for i, j in enumerate(js)))
    index = {s: i for i, s in enumerate(states)}
    dest = np.zeros((99, 7, 2), np.int16)
    for i, state in enumerate(states[:99]):
        for j in set(range(7)) - dict(state).keys():
            for bit in range(2):
                dest[i, j, bit] = index[tuple(sorted((*state, (j, bit))))]
    return states, index, dest


STATES, INDEX, NEXT = histories()
LAYERS = (slice(0, 1), slice(1, 15), slice(15, 99))
POWER = np.array([1, 2, 4, 8, 16, 32, 64], np.uint8)


def pop(x):
    return np.bitwise_count(x).astype(np.int16)


def bits(columns):
    c = columns[:, 0].astype(np.uint32) | (columns[:, 1].astype(np.uint32) << 16)
    b = (c[:, None, :] >> np.arange(32, dtype=np.uint32)[:, None]) & 1
    return c, (b @ POWER).astype(np.uint8)


class Grid:
    def __init__(self, columns):
        self.columns = columns
        self.systems = len(columns)
        self.test, self.words = bits(columns)
        self.live = np.empty((self.systems, len(STATES)), np.uint32)
        self.live[:, 0] = np.uint32(0xFFFFFFFF)
        for i, state in enumerate(STATES[1:], start=1):
            j, bit = state[-1]
            match = self.test[:, j] if bit else ~self.test[:, j]
            self.live[:, i] = self.live[:, INDEX[state[:-1]]] & match
        left = self.live & 65535
        right = self.live >> 16
        self.a, self.b = pop(left), pop(right)
        self.w = self.a + self.b
        self.specimens = pop(left | right)
        self.matched = pop(left & right)
        # Every public cell is a union of full response equivalence classes.
        leaders = np.zeros(self.systems, np.uint32)
        for i, words in enumerate(self.words.tolist()):
            leaders[i] = sum(1 << words.index(w) for w in set(words))
        self.classes = pop(self.live & leaders[:, None])
        self.yes = pop(self.live[:, :, None] & self.test[:, None, :])
        self.minority = np.minimum(self.yes, self.w[:, :, None] - self.yes)
        self.legal = self.minority[:, :99] > 0
        require(not np.any(self.legal & (NEXT[..., 0] == 0)), "repeated informative test")
        require(np.array_equal(self.legal.any(axis=-1), self.classes[:, :99] > 1), "stop condition")
        self.child_features, self.codes = self.inputs()

    def inputs(self):
        """Tabulate each distinct child type once. Mask only the name count."""
        raw = np.stack(
            (
                self.w,
                self.specimens,
                self.classes,
                np.minimum(self.a, self.b),
                np.maximum(self.a, self.b),
                (self.minority > 0).sum(-1),
                self.minority.sum(-1),
                self.minority.max(-1),
            ),
            axis=-1,
        )
        require(raw.min() >= 0 and raw.max() < 256, "feature encoding")
        flat = raw.reshape(-1, 8).astype(np.uint8)
        _, ids, inverse = np.unique(flat.view("V8").ravel(), return_index=True, return_inverse=True)
        w, n, c, low, high, count, minority, peak = flat[ids].T.astype(np.float64)
        den = np.maximum(w, 1.0)
        table = np.column_stack(
            [v for x in (w, n, c, low, high) for v in (x / 32, 1 / (1 + x))]
            + [count / 7, 2 * minority / (den * 7), 2 * peak / den]
        )
        masked = table.copy()
        expected = w - low * high / 16
        masked[:, 2] = expected / 32
        masked[:, 3] = 1 / (expected + 1)
        return (table, masked), inverse.reshape(self.live.shape)

    def raw(self, masked):
        return self.child_features[int(masked)][self.codes]


def priority_map(order):
    """Priority winner of every nonempty seven-bit subset, or -1 for the empty set."""
    require(
        np.array_equal(np.sort(order, axis=1), np.broadcast_to(np.arange(7), order.shape)),
        "invalid priority",
    )
    eligible = (np.arange(128)[:, None] >> order[:, None, :]) & 1
    ranked = eligible.argmax(axis=2)
    answer = np.take_along_axis(order, ranked, axis=1).astype(np.int8)
    answer[:, 0] = -1
    return answer


def ties(values, available):
    best = np.where(available, values, -np.inf).max(axis=-1, keepdims=True)
    return ((available & (values == best)) @ POWER).astype(np.uint8)


def maximizers(grid, bank):
    """Evaluate each head on the compressed count table before adding outcome values."""
    masks = np.zeros((len(bank), grid.systems, 99), np.uint8)
    lo, hi = (grid.codes[:, NEXT[:, :, b]] for b in (0, 1))
    for k, (name, p) in enumerate(bank.items()):
        features = grid.child_features[int(name.startswith(("masked-", "initial_masked-")))]
        for h, level in enumerate(LAYERS):
            x = features @ p[f"{h}.0.weight"].T + p[f"{h}.0.bias"]
            scalar = np.tanh(x) @ p[f"{h}.2.weight"][0]
            score = scalar[lo[:, level]] + scalar[hi[:, level]]
            require(np.isfinite(score).all(), "nonfinite policy", name)
            masks[k, :, level] = ties(np.rint(1_000_000 * score), grid.legal[:, level])
    return masks


def greedy(masks, order):
    return priority_map(order)[np.arange(len(order)), masks.swapaxes(1, 2)].swapaxes(1, 2)


def trees(nodes):
    """Read the action at each reachable vertex of the seven-node binary heap."""
    k, n, h = nodes.shape
    require(h == 99, "invalid policy states")
    output = np.full((k, n, 7), -1, np.int8)
    address = np.zeros_like(output, np.int16)
    for i in range(7):
        state = address[:, :, i]
        selected = np.take_along_axis(nodes, state[..., None], axis=2)[..., 0]
        if i:
            selected = np.where(output[:, :, (i - 1) // 2] < 0, -1, selected)
        output[:, :, i] = selected
        if i < 3:
            address[:, :, 2 * i + 1 : 2 * i + 3] = NEXT[state, np.maximum(selected, 0)]
    return output
