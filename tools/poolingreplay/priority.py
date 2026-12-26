"""Lossless priority outcomes with repeated deployment behavior evaluated once."""

from math import factorial
import numpy as np

from tools.bindingreplay.baselines import fixed, fixed_choices, policies
from tools.bindingreplay.trees import Replay, integer_max

from . import REFERENCES, require
from .inputs import changed


def baselines(chunk, engine):
    g = chunk.cases
    ref = {}
    selector = None
    for name, mask in policies(engine):
        if name == "shared" and not chunk.paired:
            continue
        if name == "oracle":
            selector = mask[1:]
        key = {"entropy_last": "last", "oracle": "analytic"}.get(name, name)
        t = engine.replay(*mask)
        ref[key] = t[..., :3]
    ref["fixed"] = fixed(engine)[..., :3]
    order = REFERENCES if chunk.paired else REFERENCES[:-1]
    if chunk.cohort == "paired":
        slots = [changed(row) for row in g.words.tolist()]
        selected = np.arange(g.m)[None, :] == np.array(slots)[:, None]
        value = (1 + 3 * g.n) * g.forced - g.cost
        for name, allowed in (("changed", selected), ("other", ~selected)):
            ref[name] = engine.replay(integer_max(value, allowed), *selector)[..., :3]
            require(
                np.all((ref[name][..., 0] == np.asarray(slots)[:, None]) == (name == "changed")),
                "slot restriction",
                name,
            )
        order += ("changed", "other")
    require(set(ref) == set(order), "wrong references")
    if chunk.paired:
        for name in ("random", "entropy", "last", "witness", "shared"):
            starts = ref[name][..., 0]
            require(np.array_equal(starts[::2], starts[1::2]), "inconsistent opening", name)
        require(
            np.array_equal(ref["fixed"][::2, :, 1], ref["fixed"][1::2, :, 1]),
            "different best fixed counts",
        )
    for name in ("shared", "analytic", "changed", "other"):
        if name not in ref:
            continue
        test, wins, cost = ref[name].transpose(2, 0, 1)
        require(np.array_equal(wins, g.forced[engine.owners, test]), "suboptimal suffix", name)
        require(np.array_equal(cost, g.cost[engine.owners, test]), "wrong suffix charges", name)
        if name == "analytic":
            require(np.all(wins == g.forced.max(axis=-1, keepdims=True)), "adaptive value")
        if name == "shared":
            require(np.array_equal(test[::2], test[1::2]), "different shared opening")
            peak = (g.forced[::2] + g.forced[1::2]).max(axis=-1, keepdims=True)
            require(np.all(wins[::2] + wins[1::2] == peak), "shared value")
    return order, np.stack([ref[k] for k in order])


def legal(chosen, allowed):
    require(chosen.dtype == np.uint8, "wrong mask dtype")
    require(np.all((chosen & ~allowed) == 0), "nonsplitting choice")
    require(np.all((chosen == 0) == (allowed == 0)), "missing decision")


def distinct_rows(*arrays):
    packed = np.ascontiguousarray(np.column_stack([x.reshape(len(x), -1) for x in arrays]))
    signature = packed.view(np.dtype((np.void, packed.strides[0]))).ravel()
    _, indices, inverse = np.unique(signature, return_index=True, return_inverse=True)
    return indices, inverse


def compact(engine, i, first, middle, final):
    """Group identical effective trees, keeping all ties that may affect the return.

    On a two-reading cell with two names every splitter earns two.
    With more than two it earns either zero or one. A split at the
    final stage has the same cost regardless of payoff. If all tied
    splitters have a common payoff, the last choice need not be expanded
    over priorities. Mixed last choices retain their complete bit masks.
    """
    g = engine.cases
    bits = np.left_shift(np.uint8(1), np.arange(g.m, dtype=np.uint8))
    for a, v in zip((first, middle, final), engine.legal, strict=True):
        legal(a, v[i])
    second = np.where((first[:, None, None] & bits[None, :, None]) != 0, middle, 0)
    active = ((second[..., None] & bits) != 0).swapaxes(2, 3)[..., None]
    yield3 = engine.yield3[i]
    hits = (yield3 > 0) @ bits
    can_win = (hits & final) != 0
    can_lose = (~hits & final) != 0
    count = g.count[i]
    common = np.where(count == 1, 1, can_win * (1 + (count == 2).astype(np.uint8)))
    tag = np.where(can_win & can_lose, final, 128 + common).astype(np.uint8)
    tag = np.where(active, tag, 0)
    keep, inverse = distinct_rows(first, second, tag)
    root = engine.win[first[keep]]
    pid = engine.ranks
    unit = keep[:, None]
    cost = np.full(root.shape, g.n, dtype=np.int16)
    wins = np.zeros_like(cost)
    for b in (0, 1):
        size = engine.first[i, root, b]
        action = engine.win[second[unit, root, b], pid]
        cost += np.where(size > 1, engine.cost2[i, root, b, action], 0)
        wins += size == 1
        for c in (0, 1):
            t = tag[unit, root, action, b, c]
            mixed = (t != 0) & (t < 128)
            payoff = t & 127
            if mixed.any():
                k, p = np.nonzero(mixed)
                a = action[k, p]
                j = root[k, p]
                z = engine.win[t[k, p], p]
                payoff[k, p] = yield3[j, a, b, c, z]
            wins += payoff
    require(np.all(wins <= g.forced[i, root]) and np.all(cost <= 3 * g.n), "impossible return")
    trace = np.stack((root, wins, cost), axis=-1).astype(np.uint8)
    return trace, inverse


def archive(chunk, predictions):
    """One local index per policy and arm, one integer trajectory per unique index."""
    g = chunk.cases
    engine = Replay(g)
    names, basic = baselines(chunk, engine)
    learned = len(predictions["fmax"])
    ix = np.empty((len(names) + learned, g.arms), np.int32)
    offset = 0
    blocks = []
    for i in range(g.arms):
        actions, recover = compact(
            engine,
            i,
            predictions["fmax"][:, i],
            predictions["smax"][:, i],
            predictions["emax"][:, i].swapaxes(2, 3),
        )
        ix[:learned, i] = offset + recover
        ix[learned:, i] = offset + len(actions) + np.arange(len(names))
        blocks.extend((actions, basic[:, i]))
        offset += len(actions) + len(names)
    blocks = np.concatenate(blocks, axis=0)
    require(blocks.shape == (offset, factorial(g.m), 3), "trace dimensions")
    winning, charges = fixed_choices(engine)
    require(np.all(g.n <= blocks[..., 2]), "undercharged purchase")
    return names, dict(traces=blocks, positions=ix, batch=256 * winning - charges)
