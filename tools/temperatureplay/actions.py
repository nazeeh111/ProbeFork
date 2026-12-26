"""Generate all decisions using only public columns and past observations."""

from __future__ import annotations

from functools import cache

import numpy as np

from tools.unknowncheck.inputs import require

from .models import select


def classical(columns):
    """Entropy and entropy rollout for both budgets, ties by first column.

    Under a uniform prior, a more balanced binary split has higher entropy.
    A rollout evaluates each first measurement followed by the entropy policy,
    then uses balance as the secondary key. Replan after each purchase.
    """
    cols = tuple(map(int, columns))
    out = np.full((2, 2, 16, 4), -1, np.int8)

    @cache
    def options(state):
        legal = []
        for i, c in enumerate(cols):
            y = c & state
            n = state ^ y
            if y and n:
                legal.append((min(y.bit_count(), n.bit_count()), -i, y, n))
        return legal

    @cache
    def tail(state, h):
        if not options(state):
            return state.bit_count()
        if h == 0:
            return 0
        _, _, y, n = max(options(state))
        return tail(y, h - 1) + tail(n, h - 1)

    for mode in range(2):
        for b in range(2):
            frontier = [65535]
            for t in range(3 + b):
                following = []
                for state in frontier:
                    if not options(state):
                        continue
                    h = 2 + b - t
                    if mode:
                        _, _, key, y, n = max(
                            (tail(a, h) + tail(z, h), rank, j, a, z)
                            for rank, j, a, z in options(state)
                        )
                    else:
                        _, key, y, n = max(options(state))
                    while state:
                        row = (state & -state).bit_length() - 1
                        out[mode, b, row, t] = -key
                        state &= state - 1
                    following.extend((y, n))
                frontier = following
    options.cache_clear()
    tail.cache_clear()
    return out


def tree(cols, h, *, rng=None, native=None, actor=None):
    """Take one action per information set. No stored trace enters this function."""
    ids = np.arange(len(cols))
    live = np.full(len(cols), 65535, np.uint32)
    answer = np.full((len(cols), 16, 4), -1, np.int8)
    nodes = 0
    for t in range(h):
        left = cols[ids] & live[:, None]
        legal = (left != 0) & (left != live[:, None])
        pending = legal.any(1)
        ids, live, legal = ids[pending], live[pending], legal[pending]
        if not len(ids):
            break
        nodes += len(ids)
        if rng is not None:
            action = np.where(legal, rng.random(legal.shape), -1.0).argmax(1)
        else:
            action = select(native, actor, cols[ids], live, h - t)
        require(legal[np.arange(len(ids)), action].all(), "non-informative choice")
        branch, row = np.nonzero((live[:, None] >> np.arange(16, dtype=np.uint32)) & 1)
        answer[ids[branch], row, t] = action[branch]
        y = cols[ids, action] & live
        live = np.concatenate((y, live ^ y))
        ids = np.tile(ids, 2)
    return answer, nodes


def exact(a, b, *context):
    if not np.array_equal(a, b):
        if np.shape(a) != np.shape(b):
            raise ValueError(*context, "shape", np.shape(a), np.shape(b))
        where = tuple(map(int, np.argwhere(a != b)[0]))
        raise ValueError(*context, where, a[where], b[where])


def replay(native, models, index, cols, traces):
    """Match every history, including early stops and duplicated baseline trees."""
    nodes = 0
    for a in range(2):
        menus = cols[:, a]
        controls = np.stack([classical(c) for c in menus], axis=1)
        exact(controls, traces[2:, 0, :, :, a], "entropy and rollout", a)
        for b in range(2):
            rng = np.random.default_rng(26130000 + 100 * index + 10 * b + a)
            paths, _ = tree(menus, b + 3, rng=rng)
            exact(paths, traces[1, 0, :, b, a], "random", b, a)
            for j, (model, _) in enumerate(models):
                paths, n = tree(menus, b + 3, native=native, actor=model)
                exact(paths, traces[0, j, :, b, a], "selector", j, b, a)
                nodes += n
    require((traces[1:] == traces[1:, :1]).all(), "baseline paths vary between readers")
    return nodes
