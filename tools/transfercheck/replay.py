"""Audit every tied maximizer and every global test priority.

For each state the response to a priority is (direct count, direct cost,
replanned count, replanned cost). Two continuations are interchangeable only
if these responses agree for every priority. This lets many actors share
small lookup tables without sampling ties or treating them as independent.
"""

from __future__ import annotations

from functools import cache
from itertools import permutations
from math import factorial

import numpy as np

from . import NAMES, RESTRICTED, require


def bitsets(flags):
    return np.packbits(flags, axis=-1, bitorder="little")[..., 0]


def choices(g, logits, names=NAMES):
    active = np.flatnonzero(g.stop < 0)
    sides = g.balance[active]
    allowed = sides > 0
    masks = np.zeros((len(names), len(g.stop)), dtype="u1")

    def winners(a):
        scores = np.where(allowed, a, -np.inf)
        return bitsets(allowed & (scores == scores.max(1)[:, None]))

    # For a non-singleton, the last step certifies zero unless a branch is
    # a singleton. In the two-row case both branches are always singletons.
    masks[0, active] = winners(sides)
    last = (g.h[active, None] == 1) & (sides == 1)
    masks[1, active] = winners(sides + (g.n + 1) * last)
    lookup = g.ids[:, active]
    for i, (label, values) in enumerate(zip(names[2:], logits, strict=True), 2):
        limited = label.split(":")[0] in RESTRICTED
        masks[i, active] = winners(values[lookup[int(limited)]])
    require((masks[:, active] > 0).all(), "policy missing an informative choice")
    return masks


@cache
def priority(m):
    """Lexicographic permutations. A larger rank means earlier in that order."""
    orders = np.array(list(permutations(range(m))), dtype="u1")
    ranks = (m - orders.argsort(axis=1)).astype("i2").T
    pick = np.zeros((1 << m, len(orders)), dtype="u1")
    for mask in range(1, 1 << m):
        position = ((mask >> orders) & 1).argmax(1)
        pick[mask] = orders[np.arange(len(orders)), position]
    return pick, ranks


def last_table(g, ties):
    """Only the priority of isolating tests can affect final-step counts."""
    pick, _ = priority(g.m)
    at = np.flatnonzero((g.h == 1) & (g.stop < 0))
    winning = bitsets(g.balance[at] == 1)
    codes = (g.size[at].astype("i4") << 16) | (winning.astype("i4") << 8) | ties[:, at]
    unique, loc = np.unique(codes, return_inverse=True)
    w, good, mask = unique >> 16, (unique >> 8) & 255, unique & 255
    best = (good > 0).astype("u1") + (w == 2)
    outcomes = np.empty((len(unique) + 1, factorial(g.m), 4), dtype="u1")
    outcomes[0] = (1, 0, 1, 0)  # singleton, already stopped
    outcomes[1:, :, 0] = best[:, None] * ((good[:, None] >> pick[mask]) & 1)
    outcomes[1:, :, 2] = best[:, None]
    outcomes[1:, :, 1::2] = w[:, None, None]
    return table(g, ties.shape[0], at, loc.reshape(codes.shape) + 1, outcomes)


def table(g, policies, active, loc, responses):
    """Intern priority vectors on arrival, limiting peak working memory."""
    groups = {}

    def intern(row):
        return groups.setdefault(row.tobytes(), len(groups))

    ids = np.fromiter((intern(row) for row in responses), dtype="i4")
    codes = np.full((policies, len(g.h)), ids[0], dtype="i4")
    codes[:, active] = ids[loc]
    vectors = np.frombuffer(b"".join(groups), dtype="u1")
    return codes, vectors.reshape(len(groups), factorial(g.m), 4)


def evaluate(g, patterns, lower):
    """Simulate each candidate directly. Execute the chosen plan recursively."""
    pick, ranks = priority(g.m)
    priorities = np.arange(factorial(g.m))
    result = np.empty((len(patterns), len(priorities), 6), dtype="u1")
    batch = max(1, 65536 // len(priorities))
    for start in range(0, len(patterns), batch):
        p = patterns[start : start + batch]
        size, mask = p[:, 0, None], p[:, 1]
        balance = p[:, 2 : 2 + g.m, None]
        left, right = p[:, 2 + g.m :: 2], p[:, 3 + g.m :: 2]
        after = lower[left] + lower[right]
        # Candidate comparison uses only *direct* success on each child.
        # Lower-order terms implement row balance, then the same public order.
        score = ((g.n + 1) * after[..., 0].astype("i2") + balance) * g.m + ranks
        chosen = np.where(balance > 0, score, -1).argmax(1)
        simple = pick[mask]
        which = np.arange(len(p))[:, None]
        direct = after[which, simple, priorities]
        planned = after[which, chosen, priorities]
        require(
            (planned[..., 2] >= planned[..., 0]).all()
            and (planned[..., 0] >= direct[..., 0]).all(),
            "lookahead lost certifications",
        )
        out = result[start : start + len(p)]
        out[..., 0], out[..., 1], out[..., 2] = simple, direct[..., 0], size + direct[..., 1]
        out[..., 3], out[..., 4], out[..., 5] = chosen, planned[..., 2], size + planned[..., 3]
    return result


def patterns(g, states, ties, child):
    """Children may be exchanged, since both branches use the same priority."""
    spec = np.empty((len(ties), len(states), 2 + 3 * g.m), dtype="i4")
    spec[:, :, 0] = g.size[states]
    spec[:, :, 1] = ties[:, states]
    spec[:, :, 2 : 2 + g.m] = g.balance[states]
    pairs = child[:, g.to[states]]
    pairs.sort(axis=-1)
    spec[:, :, 2 + g.m :] = pairs.reshape(len(ties), len(states), -1)
    return spec


def decisions(g, ties):
    """Yield one event array per actor. Each row corresponds to one entire order."""
    final, last = last_table(g, ties)
    at = np.flatnonzero((g.h == 2) & (g.stop < 0))
    p = patterns(g, at, ties, final)
    raw = p.view(f"V{p.shape[-1] * p.itemsize}").ravel()
    _, index, inverse = np.unique(raw, return_index=True, return_inverse=True)
    distinct = p.reshape(len(raw), -1)[index]
    del p, raw, final

    def responses():
        # The planner at the root needs only successes and costs of child policies.
        yield np.tile(np.array([1, 0, 1, 0], dtype="u1"), (factorial(g.m), 1))
        for start in range(0, len(index), 256):
            events = evaluate(g, distinct[start : start + 256], last)
            yield from np.ascontiguousarray(events[:, :, [1, 2, 4, 5]])

    ids, lower = table(g, len(ties), at, inverse.reshape(len(ties), -1) + 1, responses())
    for p in patterns(g, np.arange(g.roots), ties, ids):
        yield evaluate(g, p, lower)


def replay(path, graph, logits):
    fields = {
        "owner",
        "live",
        "h",
        "nodes",
        "features",
        "names",
        "q",
        "weights",
        "ties",
        "fixed",
        "events",
        "optimum_cost",
        "columns",
        "last",
    }
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted(fields), f"archive fields at {path}")
        require(tuple(archive["names"].tolist()) == NAMES, f"policy names in {path}")
        data = {k: archive[k] for k in fields - {"names", "events"}}
        loc = graph.check(data)
        masks = choices(graph, logits)
        require(
            data["ties"].dtype == np.uint8 and np.array_equal(data["ties"], masks[:, loc]),
            f"wrong tied actions at {path}",
        )
        observations = archive["events"]
    shape = (len(NAMES), graph.roots, factorial(graph.m), 6)
    require(observations.shape == shape and observations.dtype == np.uint8, "event schema")
    for label, row, expected in zip(NAMES, observations, decisions(graph, masks), strict=True):
        if not np.array_equal(row, expected):
            address = tuple(np.argwhere(row != expected)[0])
            raise ValueError(
                f"{label} at {path.name}{address}: {row[address]} != {expected[address]}"
            )
    return observations, int((np.bitwise_count(masks) > 1).sum())
