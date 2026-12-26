"""One-copy lookahead, complete physical transcripts and public proof counts."""

from hashlib import sha256

import numpy as np

from tools.refinecheck.copies import decisions, replay
from tools.refinecheck.search import Search
from tools.structurecheck import SEEDS, equal, fingerprint, require

from . import GROUPS


def signs(models):
    table = np.zeros((len(models), 33, 17), dtype=bool)
    valid = []
    for i, head in enumerate(models):
        failures = []
        for n in range(1, 17):
            for s in range(n, 2 * n + 1):
                verdict = head.signed(s, n)
                table[i, s, n] = verdict
                if verdict != (n == 1):
                    failures.append((s, n))
        valid.append(not failures)
        require(head.certified(2) == valid[-1], "sign certificate", head.label)
        a, b, c = head.scaled
        if 2 * b + c == 0:
            require(valid[-1] == (a + c > 0 >= a + 2 * c), "projected sign", head.label)
    return table, np.array(valid)


def recorded(history):
    # Independent replay uses four-bit digits 2*test + reading + 1.
    # Recover the three-bit action-only digits of the deployment file.
    result = np.zeros_like(history, dtype=np.int16)
    for depth in range(3):
        digits = (history >> (4 * depth)) & 15
        result += ((digits + 1) // 2).astype(np.int16) << (3 * depth)
    return result


def play(rows, columns, models, seed=261421):
    pairs, size = len(rows), len(models)
    equal(columns.shape, (2 * pairs, 2, 7), "measured columns")
    rng = np.random.default_rng(seed)
    shared = {
        "ids": np.array([r["id"] for r in rows]),
        "columns": columns,
        "roster": np.array([p.label for p in models]),
        "weights": np.array([p.weights for p in models], dtype=np.float64),
        "forced": np.empty((pairs, 2, 7), dtype=np.int16),
        "priority": np.repeat([rng.permutation(7) for _ in rows], 2, axis=0).astype(np.int8),
    }
    layout = {
        "actions": (7, np.int8),
        "live": (32, np.uint32),
        "spent": (32, np.uint8),
        "record": (32, np.int16),
        "specimen": (32, bool),
        "positive": (32, bool),
    }
    run = {k: np.empty((2 * pairs, size, n), dtype=t) for k, (n, t) in layout.items()}
    table, certified = signs(models)
    maxima = sha256()
    for j, block in enumerate(columns):
        packed = tuple(int(x) + (int(y) << 16) for x, y in zip(*block, strict=True))
        graph = Search(16, packed, 3)
        forced = [v[0] for v in graph.openings]
        equal(forced, rows[j // 2]["forced"][j % 2], "forced opening values", j)
        shared["forced"][j // 2, j % 2] = forced
        masks = graph.choices(models, (1,), full_only=True)
        for key in sorted(masks):
            maxima.update(masks[key].tobytes())
        trees, _ = decisions(graph, masks, shared["priority"][j])
        walked = replay(packed, trees)
        for key in ("actions", "live", "spent"):
            run[key][j] = walked[key]
        run["record"][j] = recorded(walked["history"])
        live = walked["live"]
        # An early stop is allowed only when all remaining readings are constant.
        for column in packed:
            yes = live & column
            require(((walked["spent"] == 3) | (yes == 0) | (yes == live)).all(), "early stop", j)
        mass = np.bitwise_count(live)
        names = np.bitwise_count((live & 65535) | (live >> 16))
        run["specimen"][j] = names == 1
        run["positive"][j] = table[np.arange(size)[:, None], mass, names]
    first = run["actions"][:, :, 0]
    require((first >= 0).all(), "missing opening")
    prices = shared["forced"].reshape(-1, 7)
    run["continuation"] = np.take_along_axis(prices, first, axis=1)
    require((run["specimen"].sum(axis=2) <= run["continuation"]).all(), "exceeded exact price")
    require(
        np.array_equal(run["specimen"][:, certified], run["positive"][:, certified]),
        "certified head made terminal sign error",
    )
    return {**shared, **run}, certified, maxima.hexdigest()


def summary(run, certified):
    choices = run["forced"]
    common = choices.sum(axis=1).max(axis=1)
    optimal = choices.max(axis=2).sum(axis=1)
    require((optimal > common).all(), "missing conflict")
    opening = run["actions"][:, :, 0]
    win, positive = run["specimen"], run["positive"]
    world_axes = (0, 2)
    best = choices.max(axis=2).reshape(-1, 1)

    def both(values):
        return ((values[::2] == best[::2]) & (values[1::2] == best[1::2])).sum(axis=0)

    per_head = {
        "success": win.sum(axis=world_axes),
        "purchases": run["spent"].sum(axis=world_axes),
        "switch": (opening[::2] != opening[1::2]).sum(axis=0),
        "continuation": run["continuation"].sum(axis=0),
        "both_best": both(run["continuation"]),
        "both_optimal": both(win.sum(axis=-1)),
        "certified": certified.astype(int),
        "false_positive": (positive & ~win).sum(axis=world_axes),
        "false_negative": (~positive & win).sum(axis=world_axes),
    }
    grouped = {}
    for group in GROUPS:
        members = np.array([k == group or k.startswith(group + "-") for k in run["roster"]])
        require(members.sum() == (1 if group in ("hand", "flat") else len(SEEDS)), group)
        raw = {k: int(v[members].sum()) for k, v in per_head.items()}
        worlds = int(members.sum()) * 64 * len(common)
        grouped[group] = dict(
            **raw,
            worlds=worlds,
            rate=raw["success"] / worlds,
            mean_purchases=raw["purchases"] / worlds,
        )
    return {
        "common": int(common.sum()),
        "optimum": int(optimal.sum()),
        "prices": int(choices.size),
        "worlds_per_head": 64 * len(common),
        "groups": grouped,
        "by_head": {k: v.tolist() for k, v in per_head.items()},
        "arrays": fingerprint(run),
    }
