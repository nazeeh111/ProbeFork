"""Replay actual world paths. Group identical terminal transcripts to recover evidence."""

import numpy as np

from . import CLASSICAL, GOALS, require
from .grid import pop

MEASURES = (
    "specimen",
    "assisted",
    "joint",
    "spent",
    "identified",
    "ambiguity",
    "assisted_only",
    "assumed_claim",
    "unsupported",
    "false_name",
    "opens_changed",
    "uses_changed",
)
WORLDS = np.arange(32, dtype=np.uint32)
COLUMNS = np.uint32(1) << WORLDS
NAME = np.uint32(1) << (WORLDS % 16)


def worlds(g, actions):
    """Move the actual 32 worlds one purchase at a time, retaining stopped paths."""
    k, n, b = actions.shape
    require((n, b) == (g.systems, 7) and ((actions >= -1) & (actions < 7)).all(), "action range")
    changed = g.columns[:, 0] != g.columns[:, 1]
    require((changed.sum(axis=-1) == 1).all(), "intervention count")
    slot = changed.argmax(axis=1)[None, :, None]
    node = np.zeros((k, n, 32), np.int16)
    tested = np.zeros_like(node, dtype=bool)
    spent = np.zeros_like(node, dtype=np.uint8)
    offset = (15 * np.arange(k * n, dtype=np.int32)).reshape(k, n, 1)
    for start, stop in ((0, 1), (1, 3), (3, 7)):
        chosen = np.take_along_axis(actions, node, axis=-1)
        buy = chosen >= 0
        used = chosen == slot
        require(not np.any(tested & used), "repeated changed measurement")
        tested |= used
        spent += buy
        answer = (g.words[None] >> chosen.clip(min=0)) & 1
        node = np.where(buy, 2 * node + 1 + answer, node)
        # Each executed split must reach both children. Empty subtrees cannot act.
        cells = np.bincount((node + offset).ravel(), minlength=k * n * 15).reshape(k, n, 15)
        children = cells[:, :, 2 * start + 1 : 2 * stop + 1].reshape(k, n, stop - start, 2)
        require(
            np.array_equal(children.min(axis=-1) > 0, actions[:, :, start:stop] >= 0),
            "empty or constant purchase",
            start,
        )
    # The sum of distinct powers of two is at most 2^32−1 and hence
    # exactly representable even with floating-point bincount weights.
    ids = (node + offset).ravel()
    represented = np.bincount(ids, weights=np.tile(COLUMNS, k * n), minlength=k * n * 15).astype(
        np.uint32
    )
    live = represented[ids].reshape(k, n, 32)
    require(np.all((live & COLUMNS) != 0), "true world missing")
    left = live & 65535
    right = live >> 16
    specimen = (left | right) == NAME
    assisted = np.where(WORLDS < 16, left, right) == NAME
    classes = g.words[:, :, None] == g.words[:, None, :]
    full = classes.astype(np.uint32) @ COLUMNS
    joint = live == full[None]
    identified = live == COLUMNS
    require(not np.any(specimen & ~assisted), "nonmonotone evidence")
    require(not np.any(identified & ~joint), "individual without complete response")

    # A nominal assertion is evaluated against the public set and the
    # actual specimen separately. A lucky name is still unjustified.
    def assume(side):
        result = np.ones(live.shape, np.uint8)
        result[side == 0] = 0
        claim = pop(side) == 1
        result[claim & specimen] = 2
        result[claim & ~specimen & (side == NAME)] = 3
        result[claim & ~specimen & (side != NAME)] = 4
        return result

    u, v = assume(left), assume(right)
    informed = np.where(WORLDS < 16, u, v)
    require(
        np.array_equal(assisted, informed >= 2) and ((informed > 0) & (informed < 4)).all(),
        "nominal status conditional on truth",
    )
    trace = dict(
        live=live,
        spent=spent,
        specimen=specimen,
        assisted=assisted,
        joint=joint,
        identified=identified,
        assumed_left=u,
        assumed_right=v,
    )
    return trace, tested, actions[:, :, 0] == slot[:, :, 0]


def account(g, actions, oracle):
    trace, used, opening = worlds(g, actions)
    require(
        not np.any((trace["spent"][len(CLASSICAL) :] < 3) & ~trace["joint"][len(CLASSICAL) :]),
        "premature neural submission",
    )
    for target in GOALS:
        total = trace[target].sum(axis=-1, dtype=np.int32)
        optimum = CLASSICAL.index(target)
        require(
            (total <= oracle[target]).all() and np.array_equal(total[optimum], oracle[target]),
            "score exceeds attainable value",
            target,
        )
        require(
            np.array_equal(trace["spent"][optimum].sum(1), oracle[target + "_cost"]),
            "nonminimal optimal cost",
            target,
        )
    actual = trace["specimen"][CLASSICAL.index("assisted")].sum(axis=-1)
    require(
        np.all((oracle["cheap_low"] <= actual) & (actual <= oracle["cheap_high"])),
        "outside least-cost envelope",
    )
    require(
        np.array_equal(trace["specimen"][CLASSICAL.index("fixed")].sum(axis=-1), oracle["fixed"]),
        "batch value",
    )
    # Twice the ordinary count, so averaging nominal assumptions is integral.
    units = {k: 2 * trace[k].sum(axis=2, dtype=np.int32) for k in MEASURES[:5]}
    units["ambiguity"] = units["joint"] - units["identified"]
    units["assisted_only"] = units["assisted"] - units["specimen"]
    for label, minimum in zip(MEASURES[7:10], (2, 3, 4), strict=True):
        units[label] = sum(
            (trace["assumed_" + x] >= minimum).sum(axis=2, dtype=np.int32)
            for x in ("left", "right")
        )
    units["opens_changed"] = 64 * opening.astype(np.int32)
    units["uses_changed"] = 2 * used.sum(axis=2, dtype=np.int32)
    require(np.all(units["opens_changed"] <= units["uses_changed"]), "slot usage")
    return trace, np.stack([units[k] for k in MEASURES], axis=2)
