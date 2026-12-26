"""Check the training log against the worlds and actions without using the cell grid."""

from __future__ import annotations

import numpy as np

from tools.placementfit.cells import require


def replay(columns, schedule, trace):
    """Filter all 32 worlds by each purchased bit and recompute public credit."""
    row = schedule["natural_indices"].ravel().repeat(2)
    name = schedule["natural_names"].ravel().repeat(2)
    k = np.arange(len(row))
    world = name + 16 * (k % 2)
    masks = columns[row, 0] | (columns[row, 1] << 16)
    live = np.full(len(row), (1 << 32) - 1, np.int64)
    moves = trace["actions"].reshape(-1, 3)
    require(np.all((-1 <= moves) & (moves < 7)), "action range")
    for picked in moves.T:
        yes = live[:, None] & masks
        valid = (yes != 0) & (yes != live[:, None])
        buy = picked >= 0
        require(np.array_equal(buy, valid.any(axis=1)), "premature stop or excess purchase")
        require(np.all(valid[k[buy], picked[buy]]), "uninformative purchase")
        test = masks[k, picked.clip(min=0)]
        bit = ((test >> world) & 1).astype(bool)
        live[buy] &= np.where(bit, test, ~test)[buy]
    survivors = (live & 65535) | (live >> 16)
    success = survivors == 1 << name
    rewards = success.reshape(-1, 64).astype(np.float64)
    require(np.array_equal(trace["rewards"], rewards), "training rewards")
    mean = 0.5
    for step, values in enumerate(rewards):
        require(mean == trace["baseline"][step], "baseline", step)
        require(np.array_equal(values - mean, trace["multiplier"][step]), "multiplier", step)
        mean = 0.95 * mean + 0.05 * float(values.mean())
    return int(np.count_nonzero(moves >= 0))


def audit(method, columns, schedule, weights, trace):
    n = len(schedule["natural_indices"])
    layout = {
        "first": (3,),
        "last": (3,),
        "norm": (n,),
        "loss": (n,),
        "rewards": (n, 32 if method == "plan" else 64),
    }
    if method == "sample":
        layout.update(actions=(n, 64, 3), baseline=(n,), multiplier=(n, 64))
    require(trace.keys() == layout.keys(), "log fields")
    require(weights.keys() == {"weight", "bias"}, "coefficient fields")
    for key, shape in {**layout, "weight": (1, 2), "bias": (1,)}.items():
        v = trace[key] if key in trace else weights[key]
        require(v.shape == shape, key, "shape")
        require(v.dtype == (np.int8 if key == "actions" else np.float64), key, "type")
        require(np.isfinite(v).all(), key, "nonfinite")
    require(np.all(trace["norm"] >= 0), "negative gradient norm")
    for key in ("first", "last"):
        require(np.linalg.norm(trace[key]) <= 1 + 1e-14, "gradient clipping")
    if method == "sample":
        return replay(columns, schedule, trace)
    y = trace["rewards"]
    require(np.all((y >= 0) & (y <= 1)), "expected credit range")
    require(np.max(np.abs(trace["loss"] + y.mean(axis=1))) < 1e-14, "expected loss")
    return None
