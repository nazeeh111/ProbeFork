"""Independent value backups and attainable scores over free choices in greedy ties."""

import numpy as np

from tools.unknownreplay.grid import LAYERS, NEXT, greedy, ties, trees

from . import enclose, require


def encapsulate(g):
    """Recover scalar and network features once per distinct child description."""
    features = g.child_features[0]
    w, names = features[:, 0] * 32, features[:, 2] * 32
    require(np.array_equal(w[g.codes], g.w), "mass encoding")
    matches = w - names
    hidden = features[:, 6] * features[:, 8] * 64
    require(np.array_equal(matches[g.codes], g.matched), "public intersection")
    require(np.array_equal(hidden[g.codes], g.a * g.b / 16), "masked intersection")
    inverse = 1 / np.maximum(w, 1)
    return features, w, inverse, 2 * matches * inverse, 2 * hidden * inverse


def network(features, p, prefix=""):
    x = features @ p[prefix + "0.weight"].T + p[prefix + "0.bias"]
    return np.tanh(x) @ p[prefix + "2.weight"][0]


def children(value, sl):
    return value[:, NEXT[sl, :, 0]] + value[:, NEXT[sl, :, 1]]


def scores(g, inputs, tag, params):
    mode = tag.split("-")[0]
    feat, mass, inverse, share, hidden = inputs
    q = np.empty(g.legal.shape, dtype=np.float64)
    if mode == "previous":
        for depth, sl in enumerate(LAYERS):
            q[:, sl] = children(network(feat, params, str(depth) + ".")[g.codes], sl)
        return q
    if mode in ("net", "initial_net"):
        val = mass * network(feat, params)
    else:
        a, b, bias = params
        f = hidden if mode == "masked" else share
        val = 3 * mass * np.tanh(4 * (a * inverse + b * f + bias))
    leaf = val[g.codes]
    backed = leaf.copy()
    for d in (2, 1, 0):
        sl = LAYERS[d]
        # A two-purchase lookahead at the root ends on depth-two feature values.
        if mode == "next" and d == 0:
            q1 = children(leaf, LAYERS[1])
            backed[:, 1:15] = continuation(leaf[:, 1:15], q1, g.legal[:, 1:15])
        q[:, sl] = children(leaf if mode == "near" else backed, sl)
        if d and mode != "near":
            backed[:, sl] = continuation(leaf[:, sl], q[:, sl], g.legal[:, sl])
    return q


def continuation(now, actions, allowed):
    """No legal purchase means stop, even if the remaining name is not resolved."""
    best = np.where(allowed, actions, -np.inf).max(axis=2)
    return np.where(best == -np.inf, now, best)


def solve(g, bank, also_fine=True, margins=None):
    inputs = encapsulate(g)
    cells = {m: enclose.descriptors(g, m) for m in (False, True)} if margins is not None else {}
    masks = np.empty((len(bank), g.systems, 99), np.uint8)
    fine = np.empty_like(masks) if also_fine else None
    for i, (tag, p) in enumerate(bank.items()):
        q = scores(g, inputs, tag, p)
        require(np.isfinite(q).all(), "non-finite action value", tag)
        rounded = np.rint(1_000_000 * q)
        if margins is not None and not isinstance(p, dict):
            mode = tag.split("-")[0]
            margins[tag] = enclose.verify(g, cells[mode == "masked"], mode, p, rounded)
        masks[i] = ties(rounded, g.legal)
        if also_fine:
            fine[i] = ties(np.rint(1_000_000_000 * q), g.legal)
    return masks, fine


def hand(g, order, margins):
    masks, _ = solve(g, {"hand": (3.0, 1.0, -2.0)}, also_fine=False, margins=margins)
    return trees(greedy(masks, order))


def bounds(g, masks):
    """Minimum and maximum attainable successes. Each test tie may break locally."""
    stop = ((g.specimens == 1) * g.w).astype(np.int16)
    result = np.empty((2, len(masks), g.systems), np.int16)
    for i in range(0, len(masks), 16):
        codes = masks[i : i + 16]
        lo = hi = stop[:, 99:]
        for sl in LAYERS[::-1]:
            options = codes[:, :, sl]
            lower = np.where(options == 0, stop[:, sl], 33)
            upper = np.where(options == 0, stop[:, sl], -1)
            for j in range(7):
                # Addresses are relative to the next layer only. Used tests have
                # no address and never contribute to an allowed maximizing set.
                x, y = np.maximum(0, NEXT[sl, j] - sl.stop).T
                active = (options & (1 << j)) != 0
                np.minimum(lower, lo[..., x] + lo[..., y], out=lower, where=active)
                np.maximum(upper, hi[..., x] + hi[..., y], out=upper, where=active)
            lo, hi = lower, upper
        result[:, i : i + 16] = lo[..., 0], hi[..., 0]
    return result
