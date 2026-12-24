"""Check the raw sensing channels, two-trial formulas and complete common trees."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path

from probefork import Implicit, calibration_channel, calibration_value, shared_start, start_counts

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "results" / "calibration"
ORDERS = (*range(3, 11), 12, 17, 18, 19, 32, 40)
MODES = ("adaptive", "batch", "precommitted", "forecast")


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def gaps(order, j):
    if order < 7:
        return ((19, 4), (97, 51), (145, 144), (346, 432))[order - 3][j - 1]
    return (6 * 2**order - 29, 4 * 2**order - 28)[j - 1]


def tables(order):
    cfg = start_counts(order)
    n, k = cfg["rows"], 1 << order
    rows = []
    for b in range(order - 1, order + 5):
        for trials in (1, 2, 3):
            scores = {m: calibration_value(order, b, trials, mode=m) for m in MODES}
            adaptive, batch, pre, forecast = (scores[m].error for m in MODES)
            check(forecast == (Fraction(1, 2) if b < order else 0), "forecast threshold")
            check(forecast <= adaptive <= batch <= pre <= Fraction(1, 2), "order of experiments")
            if b <= order:
                check(adaptive == Fraction(1, 2), "matched orders")
            else:
                check(pre <= Fraction(n - k, 2 * n), "one-specimen bound")
                check(adaptive >= Fraction(n - k, n) ** trials / 2, "full information")
            strict = trials >= 2 and b - order in (2, 3)
            check((adaptive < batch) == strict, "strict advantage")
            if not strict:
                check(pre == batch, "feedback tie")
            if trials == 2 and strict:
                j = b - order - 1
                check((batch - adaptive) * n**2 == gaps(order, j), "two-trial difference")
                if order >= 7:
                    check((pre - batch) * n**2 == (6 if j == 1 else 0), "feedback value")
            for mode, value in scores.items():
                check(value.error == value.regret * n, "transfer")
                check(
                    value.success + value.regret == Fraction(cfg["left"] + cfg["right"], 2 * n),
                    "informed value",
                )
                rows.append(
                    dict(
                        order=order,
                        rows=n,
                        budget=b,
                        specimens=trials,
                        mode=mode,
                        error=str(value.error),
                        regret=str(value.regret),
                        success=str(value.success),
                        error_decimal=float(value.error),
                    )
                )
    return rows


def channels(order):
    n = start_counts(order)["rows"]
    results = {}
    for j in range(4):
        options = (None, *combinations(range(3), j))
        for flags in options:
            channel = calibration_channel(order, order + 1 + j, flags=flags)
            label = "adaptive" if flags is None else "fixed-" + "".join(map(str, flags))
            results[f"{order + 1 + j}/{label}"] = channel
            check(sum(a for a, b in channel) == sum(b for a, b in channel) == n, "column totals")
            check(sum(abs(a - b) for a, b in channel) == 2 << order, "total variation")
    return results


def tree(order, opening):
    """Count both populations on every branch with no arm input to the decision rule."""
    cfg = start_counts(order)
    arms = (Implicit(order, "left"), Implicit(order, "right"))
    leaves = [0, 0]
    wins = [0, 0]
    spent = [0, 0]
    visits = 0
    log = sha256()
    todo = [()]
    while todo:
        history = todo.pop()
        counts = tuple(arm.count(history) for arm in arms)
        check(max(counts) > 0, "empty branch")
        visits += 1
        j = shared_start(order, history, opening=opening)
        log.update((json.dumps([history, counts, j], separators=(",", ":")) + "\n").encode())
        if j is None:
            for i, count in enumerate(counts):
                leaves[i] += count
                wins[i] += int(count == 1)
            continue
        check(len(history) < cfg["budget"] and j not in dict(history), "invalid action")
        check(counts[0] == counts[1], "prefix match")
        for i, count in enumerate(counts):
            spent[i] += count
        for answer in (1, 0):
            child = history + ((j, answer),)
            if any(arm.count(child) for arm in arms):
                todo.append(child)
    check(leaves == [cfg["rows"]] * 2, "partition")
    check(wins == [cfg[a] - int(opening != a) for a in ("left", "right")], "common trees")
    return dict(
        order=order,
        opening=opening,
        nodes=visits,
        rows_per_arm=cfg["rows"],
        left=wins[0],
        right=wins[1],
        left_purchases=spent[0],
        right_purchases=spent[1],
        decisions=log.hexdigest(),
    )


def save(folder, name, content):
    path = (folder or OUT) / name
    if not isinstance(content, str):
        encoded = StringIO()
        writer = csv.DictWriter(encoded, list(content[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(content)
        content = encoded.getvalue()
    if folder and not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content.encode())
    check(path.read_bytes() == content.encode(), f"changed evidence {path.name}")
    print(path.name, sha256(content.encode()).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="create absent results in this directory")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    rows, bins = [], {}
    for k in ORDERS:
        rows.extend(tables(k))
        bins[k] = channels(k)
        print("order", k, "values and channels checked", flush=True)
    save(args.out, "values.csv", rows)
    save(args.out, "channels.json", json.dumps(bins, sort_keys=True, indent=2) + "\n")
    if not args.tables_only:
        plans = []
        for k in (*range(3, 10), 17, 18):
            for start in ("left", "right"):
                item = tree(k, start)
                plans.append(item)
                print(item, flush=True)
        save(args.out, "trees.csv", plans)


if __name__ == "__main__":
    main()
