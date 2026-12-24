"""Compare public tables and calibrating policies with the independent calculation."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from probefork.calibration import (
    calibration_channel,
    calibration_guess,
    calibration_tests,
    calibration_value,
)
from probefork.implicit import Implicit, shared_start
from tools.implicitcheck.large import Reference

from . import require
from .direct import candidates, feedback
from .formula import channels, encode, layout
from .inform import experiments

DATA = Path(__file__).resolve().parents[2] / "results/calibration"
ORDERS = (*range(3, 11), 12, 17, 18, 19, 32, 40)
MODES = ("adaptive", "batch", "precommitted", "forecast")
PRIOR = (1, 1)


def read(name, fields):
    with (DATA / name).open(encoding="utf8", newline="") as stream:
        parsed = csv.DictReader(stream)
        require(parsed.fieldnames == fields.split(), f"wrong fields in {name}")
        return list(parsed)


def no_duplicates(items):
    values = dict(items)
    require(len(items) == len(values), "duplicate JSON key")
    return values


def preassigned(channels_, n, r, prior):
    """Enumerate every ordered sequence and its Cartesian product of outcomes."""
    u, v = prior
    best = None
    for plan in product(channels_, repeat=r):
        missed = 0
        for outcomes in product(*plan):
            x, y, weight = u, v, 1
            for (a, b), copies in outcomes:
                x *= a
                y *= b
                weight *= copies
            missed += min(x, y) * weight
        best = missed if best is None else min(missed, best)
    return Fraction(best, (u + v) * n**r)


def prior_value(k, budget, r, prior, proposed, batches):
    n, drops = layout(k)
    successes = 6 + (2 if k == 4 else 2 * (drops // 7))
    u, v = prior
    known = Fraction(u * successes + v * (successes - 1), (u + v) * n)
    blind = Fraction(min(prior), sum(prior))
    raw = feedback([proposed], n)(r, prior)
    batch = feedback(batches, n)(r, prior)
    values = (raw, batch, preassigned(batches, n, r, prior), 0 if r and budget >= k else blind)
    results = {}
    for mode, cost in zip(MODES, values, strict=True):
        loss = Fraction(cost, n)
        answer = calibration_value(k, budget, r, prior=prior, mode=mode)
        require(
            (answer.error, answer.regret, answer.success) == (cost, loss, known - loss),
            f"value or prior error at {(k, budget, r, mode, prior)}",
        )
        results[mode] = (cost, loss, known - loss)
    return results


def distribution(k, budget, data):
    n, _ = layout(k)
    if budget <= k:
        empty = (((n, n), 1),)
        return empty, (empty,)
    if data:
        return experiments(*data, k, budget)
    a, seq = channels(k, budget - k - 1)
    return encode(k, a), tuple(encode(k, x) for x in seq)


def controller(k, budget, data):
    """Check all realized adaptive raw histories and the posterior tie rule."""
    frequencies = []
    for support in data:
        counts = Counter()
        for word in support:
            path = ()
            while True:
                actions = calibration_tests(k, budget, path)
                if not actions:
                    break
                require(
                    all(type(j) is int and 0 <= j < k + 4 for j in actions)
                    and len(path) + len(actions) <= budget,
                    "invalid calibration action",
                )
                require(
                    len(set(actions) | set(dict(path))) == len(actions) + len(path),
                    "repeated tests",
                )
                path += tuple((j, word >> j & 1) for j in actions)
            require(len(path) == budget, "premature calibration stop")
            counts[path] += 1
        frequencies.append(counts)
    a, b = frequencies
    catalog = {}
    for h in a.keys() | b.keys():
        u, v = a[h], b[h]
        require(calibration_guess(k, (h,)) == ("left" if u >= v else "right"), "wrong arm guess")
        catalog[u, v] = h
    for (x, y), h in catalog.items():
        for (u, v), g in catalog.items():
            if x * u + y * v:
                require(
                    calibration_guess(k, (h, g)) == ("left" if x * u >= y * v else "right"),
                    "wrong combined guess",
                )
            else:
                try:
                    calibration_guess(k, (h, g))
                except ValueError:
                    continue
                raise ValueError("accepted contradictory evidence")
    optimum, _ = experiments(*data, k, budget)
    # Distinct failure outputs can be pooled because they are all balanced.
    raw = Counter((a[h], b[h]) for h in a.keys() | b.keys() if a[h] != b[h])
    require(
        raw == {pair: count for pair, count in optimum if pair[0] != pair[1]},
        "adaptive controller does not realize the informative outputs",
    )
    return len(a.keys() | b.keys())


def values():
    info = json.loads((DATA / "channels.json").read_text(), object_pairs_hook=no_duplicates)
    require(set(info) == {str(k) for k in ORDERS}, "channel order list")
    expected = {}
    scored = paths = channels_checked = forecasts = 0
    for k in ORDERS:
        data = candidates(k) if k <= 9 else None
        n, _ = layout(k)
        records = {}
        if k in (3, 4):
            for absent in range(3, k + 4):
                others = [t for t in range(3, k + 4) if t != absent]
                for answers in product((0, 1), repeat=k):
                    h = tuple(zip(others, answers, strict=True))
                    arms = [Implicit(k, arm) for arm in ("left", "right")]
                    require(arms[0].count(h) == arms[1].count(h) > 0, "inconsistent forecast input")
                    x, y = [instrument.branches(h)[absent] for instrument in arms]
                    require(
                        x[0] + x[1] == y[0] + y[1] and abs(x[0] - y[0]) == 1,
                        "conditional forecast failed",
                    )
                    forecasts += 1
        for budget in range(k - 1, k + 5):
            proposed, batches = distribution(k, budget, data)
            if budget > k:
                subsets = tuple(combinations(range(3), budget - k - 1))
                for flags, engine in zip((None, *subsets), (proposed, *batches), strict=True):
                    key = "adaptive" if flags is None else "fixed-" + "".join(map(str, flags))
                    recorded = sorted((u * c, v * c) for (u, v), c in engine)
                    records[f"{budget}/{key}"] = recorded
                    require(
                        sorted(calibration_channel(k, budget, flags=flags)) == recorded,
                        "released channel differs",
                    )
            if k in (3, 4):
                paths += controller(k, budget, data)
            for r in range(1, 4):
                by_mode = prior_value(k, budget, r, PRIOR, proposed, batches)
                scored += len(by_mode)
                for mode, (error, regret, success) in by_mode.items():
                    expected[k, budget, r, mode] = (n, error, regret, success)
            if k in (3, 4, 18, 40):
                for prior in ((2, 3), (4, 6), (1, 0), (0, 1)):
                    for r in (0, 1, 2):
                        prior_value(k, budget, r, prior, proposed, batches)
                        scored += len(MODES)
        actual = {key: sorted(map(tuple, values)) for key, values in info[str(k)].items()}
        require(actual == records, f"saved channel data for k={k}")
        channels_checked += len(records)

    raw = read("values.csv", "order rows budget specimens mode error regret success error_decimal")
    for row in raw:
        key = int(row["order"]), int(row["budget"]), int(row["specimens"]), row["mode"]
        require(key in expected, "extra or repeated value")
        n, error, regret, success = expected.pop(key)
        require(
            row["rows"] == str(n)
            and row["error"] == str(error)
            and row["regret"] == str(regret)
            and row["success"] == str(success)
            and float(row["error_decimal"]) == float(error),
            f"value differs at {key}",
        )
    require(not expected, "missing values")
    return {
        "channel_rows": channels_checked,
        "value_rows": len(raw),
        "public_values": scored,
        "forecast_checks": forecasts,
        "raw_histories": paths,
    }


def replay_tree(k, strategy):
    """Enumerate decisions of the public tree, counting rows independently."""
    data = candidates(k) if k <= 9 else None
    ref = None if data else Reference(k)
    digest = sha256()
    wins = [0, 0]
    purchases = [0, 0]
    leaves = [0, 0]
    visits = 0

    def walk(h, support):
        nonlocal visits
        if support is None:
            sizes = [ref.count(arm, h) for arm in ("left", "right")]
        else:
            sizes = list(map(len, support))
        if not sum(sizes):
            return
        visits += 1
        action = shared_start(k, h, opening=strategy)
        line = json.dumps((h, sizes, action), separators=(",", ":")) + "\n"
        digest.update(line.encode())
        if action is None:
            for i, size in enumerate(sizes):
                wins[i] += size == 1
                leaves[i] += size
            return
        require(
            type(action) is int
            and 0 <= action < k + 4
            and action not in dict(h)
            and len(h) <= k
            and sizes[0] == sizes[1],
            "illegal common tree",
        )
        for i, size in enumerate(sizes):
            purchases[i] += size
        for answer in (0, 1):
            remaining = (
                None
                if support is None
                else [[w for w in group if (w >> action) & 1 == answer] for group in support]
            )
            walk(h + ((action, answer),), remaining)

    walk((), data)
    if ref:
        ref.clear()
    n, drops = layout(k)
    require(leaves == [n, n], "incomplete common tree")
    a = 6 + (2 if k == 4 else 2 * (drops // 7))
    require(
        wins == [a - int(strategy == "right"), a - 1 - int(strategy == "left")],
        "mistaken shared result",
    )
    return (visits, n, *wins, *purchases, digest.hexdigest())


def compare():
    summary = values()
    fields = "order opening nodes rows_per_arm left right left_purchases right_purchases decisions"
    trees = read("trees.csv", fields)
    missing = set(product((*range(3, 10), 17, 18), ("left", "right")))
    for row in trees:
        case = int(row["order"]), row["opening"]
        require(case in missing, "duplicate or unexpected strategy")
        missing.remove(case)
        target = tuple(map(str, replay_tree(*case)))
        require(target == tuple(row[key] for key in fields.split()[2:]), f"tree differs for {case}")
    require(not missing, "missing strategy")
    return {
        **summary,
        "trees": len(trees),
        "files": {
            key: sha256((DATA / key).read_bytes()).hexdigest()
            for key in ("trees.csv", "channels.json", "values.csv")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", dest="emit", action="store_true")
    args = parser.parse_args()
    text = json.dumps(compare(), indent=2, sort_keys=True) + "\n"
    if args.emit:
        print(text, end="")
    else:
        require(text == Path(__file__).with_suffix(".json").read_text(), "different release check")
        print("All calibration channels, values and tree records matched.")
