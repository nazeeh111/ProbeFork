"""Compare explicit one-step actions, the packaged solver and a finite census."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from itertools import product

from probefork import BlindEpisode, FeedbackOracle, Table, blind_action

from . import best_pair, bounds, census, maximum, pair

VIEWS = ("raw", "mask", "counts", "known")


def require(ok, *details):
    if not ok:
        raise ValueError(*details)


def _record(t):
    words = Counter(t.rows())
    ones = []
    payoffs = []
    for j in range(t.m):
        groups = ([], [])
        for word, weight in words.items():
            groups[word[j]].append(weight)
        ones.append(sum(groups[1]))
        payoffs.append(sum(g[0] for g in groups if len(g) == 1))
    return {
        "largest": max(words.values()),
        "ones": ones,
        "payoffs": payoffs,
        "mask": [0 < p < t.n for p in ones],
        "columns": [hex(x) for x in t.columns],
    }


def _measure(a, b):
    require(a.m == b.m and a.n == b.n, "shape")
    require(a.columns[1:] == b.columns[1:] and a.columns[0] != b.columns[0], "single change")
    x, y = _record(a), _record(b)
    # The public signal either separates the settings or forces a common choice.
    # At a one-step deadline every immediate certification survives a purchase.
    raw = max(u + v for u, v in zip(x["payoffs"], y["payoffs"], strict=True))
    known = max(x["payoffs"]) + max(y["payoffs"])
    scores = {
        "raw": raw,
        "mask": known if x["mask"] != y["mask"] else raw,
        "counts": known if x["ones"] != y["ones"] else raw,
        "known": known,
    }
    oracle = FeedbackOracle(a, b, classes=True)
    require(
        scores == {view: oracle.value(1, view).solved for view in VIEWS}, "planner disagreement"
    )
    return {"left": x, "right": y, "scores": scores}


def case(m, w, n, both):
    result = _measure(*pair(m, w, n, both=both))
    require(result["left"]["largest"] == w, "left cap")
    if both:
        require(result["right"]["largest"] == w, "right cap")
    raw = w if both else w + min(w, n - w - 2)
    require(
        result["scores"] == {"raw": raw, "mask": raw, "counts": raw + w, "known": raw + w},
        "unexpected count",
        m,
        w,
        n,
        both,
        result,
    )
    return dict(m=m, w=w, n=n, both=both, **result)


def best(m, w, n, both):
    result = _measure(*best_pair(m, w, n, both=both))
    require(result["left"]["largest"] <= w, "left cap")
    if both:
        require(result["right"]["largest"] <= w, "right cap")
    scores = result["scores"]
    g = maximum(m, w, n, both=both)
    require(scores["counts"] - scores["mask"] == g, "wrong maximum")
    return {"m": m, "w": w, "n": n, "both": both, "premium": g, **result}


def _replay(tables):
    oracle = FeedbackOracle(*tables, classes=True)
    summary = _measure(*tables)
    lhs, rhs = summary["left"], summary["right"]
    states = {
        "raw": 1,
        "known": 2,
        "mask": 1 + (lhs["mask"] != rhs["mask"]),
        "counts": 1 + (lhs["ones"] != rhs["ones"]),
    }
    for view in VIEWS:
        by_public_state = {}
        wins = 0
        for arm, t in enumerate(tables):
            for row in range(t.n):
                trial = BlindEpisode(*tables, arm, row, 1, view=view)
                obs = trial.observe()
                action = blind_action(obs, oracle)
                require(by_public_state.setdefault(obs, action) == action, "private information")
                proof, grade = trial.step(action)
                require(grade.valid and grade.spent == 1 and row in proof.candidates, "bad proof")
                wins += grade.reward
        require(len(by_public_state) == states[view], "wrong disclosure")
        require(wins == oracle.value(1, view).solved, "wrong public policy")
    return 2 * tables[0].n * len(VIEWS)


def _reject(expected, function, *args, **options):
    try:
        function(*args, **options)
    except ValueError as exc:
        require(exc.args[0] == expected, "unexpected rejection", exc.args, expected)
        return
    raise ValueError("missed negative control", expected)


def controls():
    a, b = pair(3, 1, 4)
    matched = Table(4, (4, *b.columns[1:]))  # Make e positive just on name 2.
    constant = Table(4, (0, *b.columns[1:]))
    same = _measure(a, matched)["scores"]
    different = _measure(a, constant)["scores"]
    require(same == {"raw": 2, "mask": 2, "counts": 2, "known": 3}, "identical frequencies")
    require(different == {"raw": 2, "mask": 3, "counts": 3, "known": 3}, "mask disclosure")
    extra = Table(4, (b.columns[0], b.columns[1] ^ 1, b.columns[2]))
    _reject("single change", _measure, a, extra)
    invalid = (
        (2, 1, 4, False),
        (3, 1, 3, False),
        (3, 1, 6, False),
        (3, 1, 4, True),
        (3, 2, 4, True),
        (3, 2, 9, True),
    )
    for m, w, n, both in invalid:
        _reject(
            "no pair can achieve this premium with the specified caps", pair, m, w, n, both=both
        )
    trials = sum(
        _replay(tables)
        for tables in (
            (a, b),
            pair(3, 2, 5, both=True),
            pair(4, 2, 18),
            (a, matched),
            (a, constant),
        )
    )
    return {
        "same_counts": same,
        "different_masks": different,
        "rejections": len(invalid) + 1,
        "episodes": trials,
    }


def constructions():
    entries = []
    for m, both in product(range(3, 8), (False, True)):
        tally = 0
        digest = sha256()
        for w in range(1, 10):
            interval = bounds(m, w, both=both)
            if interval is None:
                continue
            lo, hi = interval
            for n in range(lo, hi + 1):
                record = case(m, w, n, both)
                digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
                digest.update(b"\n")
                tally += 1
        entries.append({"m": m, "both": both, "cases": tally, "sha256": digest.hexdigest()})
    return entries


def verify():
    checks = controls()
    grid = census.run()
    compared = 0
    for item in grid:
        observed = {w: (a, b) for w, a, b in item["maxima"]}
        seen = {w: (a, b) for w, a, b in item["saturated"]}
        m, n = item["m"], item["n"]
        for w, both in product(range(1, n + 1), (False, True)):
            interval = bounds(m, w, both=both)
            allowed = interval is not None and interval[0] <= n <= interval[1]
            if n <= w * (1 << m):
                g = best(m, w, n, both)["premium"]
                require(g == observed.get(w, (0, 0))[int(both)], "wrong optimum", m, n, w, both)
                compared += 1
            require(
                bool(seen.get(w, (0, 0))[int(both)]) == allowed,
                "census contradicts theorem",
                m,
                w,
                n,
                both,
            )
    totals = {
        "exact_maxima": compared,
        "ordered": sum(x["ordered"] for x in grid),
        "positive": sum(x["positive"] for x in grid),
        "one_cap": sum(y[1] for x in grid for y in x["saturated"]),
        "two_caps": sum(y[2] for x in grid for y in x["saturated"]),
    }
    return {"controls": checks, "totals": totals, "census": grid, "constructions": constructions()}
