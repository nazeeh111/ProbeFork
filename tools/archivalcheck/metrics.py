"""Numerical cross-checks for raw totals and all planned comparisons."""

import csv
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

from .measurements import check


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(row, key, target):
    check(
        isclose(float(row[key]), target, abs_tol=5.1e-13, rel_tol=0),
        "rendered statistic",
        row,
        key,
        target,
    )


def compare(folder, tables, costs):
    rates = {(s, name): val for s, case in tables.items() for name, val in case["rates"].items()}
    for filename in ("summary", "stopping"):
        held = set(rates)
        for row in read(folder / f"{filename}.csv"):
            src = row["domain"]
            tag = row["policy"] + row["budget"]
            held.remove((src, tag))
            target = rates[src, tag]
            tests, n = target["spent"], target["worlds"]
            check(int(row["trials"]) == n and int(row["purchases"]) == tests, "exposure", row)
            if filename == "stopping":
                for reason, total in costs[src][tag].items():
                    check(int(row[reason]) == total, "after certainty", row, reason, total)
            else:
                for name in ("groups", "designs"):
                    check(int(row[name]) == tables[src][name], "sampling units")
                check(int(row["policies"]) * tables[src]["designs"] * 32 == n, "trained count")
                check(
                    int(row["wins"]) == target["public"]
                    and int(row["assisted"]) == target["assisted"],
                    "counts",
                    src,
                    tag,
                )
                close(row, "rate", target["public"] / n)
                close(row, "assisted_rate", target["assisted"] / n)
                close(row, "spent", tests / n)
        check(not held, "missing scores", held)
    targets = {
        (s, item["left"], item["right"]): item
        for s, case in tables.items()
        for item in case["contrasts"]
    }
    for row in read(folder / "contrasts.csv"):
        key = (row["domain"], row["left"] + row["left_budget"], row["right"] + row["right_budget"])
        ref = targets.pop(key)
        for name, field in (
            ("difference", "delta"),
            ("low", "low"),
            ("high", "high"),
            ("omit_low", "omit_min"),
            ("omit_high", "omit_max"),
        ):
            close(row, name, ref[field])
    check(not targets, "missing contrasts")


def units(folder, data, tables):
    """Recount per-group events and the four sets of identification bounds."""
    rows = defaultdict(Counter)
    for item in data:
        key = item["domain"], item["group"]
        for h, cases in item["runs"].items():
            for tag, rec in cases["runs"].items():
                totals = rows[(*key, h, tag.split("-")[0])]
                totals.update(
                    trials=len(rec["live"]),
                    wins=rec["public"].bit_count(),
                    assisted=rec["assisted"].bit_count(),
                    purchases=sum(rec["spent"]),
                )
    for x in read(folder / "groups.csv"):
        ref = rows.pop((x["domain"], int(x["group"]), x["budget"], x["policy"]))
        check(
            int(x["designs"]) == 4 and all(int(x[k]) == v for k, v in ref.items()), "wrong group", x
        )
    check(not rows, "group rows missing")
    prices = {
        (name, h): row for name, source in tables.items() for h, row in source["limits"].items()
    }
    lookup = {"costly": "too_late", "shared_loss": "foregone"}
    for x in read(folder / "limits.csv"):
        ref = prices.pop((x["domain"], x["budget"]))
        size = tables[x["domain"]]["designs"]
        check(int(x["groups"]) * 4 == int(x["designs"]) == size, "wrong design counts")
        check(int(x["worlds"]) == size * 32, "wrong population size")
        for k, v in ref.items():
            check(int(x[lookup.get(k, k)]) == v, "wrong transfer or affordability bounds", k, v, x)
    check(not prices, "missing transfer bounds")


def verify(folder, actors, data):
    """Compare only after the independent raw reconstruction is complete."""
    from .__main__ import compare as compare_paths
    from .__main__ import encode, receipt
    from .late import stopping
    from .margins import investigate
    from .measurements import designs
    from .statistics import statistics

    def original(filename):
        return json.loads(Path(__file__).with_name(filename).read_text())

    info = statistics(data)
    report = receipt(actors, data, info)
    check(report == original("receipt.json"), "independent receipt drift")
    inputs = {item["id"]: words for item, words in designs()}
    costs = stopping(data, inputs)
    tests = investigate(data, actors, inputs)
    check(encode(tests) == encode(original("margins.json")), "analytic margins changed")
    failures = [r for design in tests.values() for r in design["fits"].values()]
    check(
        len(failures) == 63 and sum(r["opening_loss"] for r in failures) == 1,
        "unexpected Plan losses",
    )
    floor = min(r[k][0] for r in failures for k in ("split", "allow_stop"))
    check(
        floor > 0
        and all(
            r[k][1] == r["public"] == r[k][2] for r in failures for k in ("split", "allow_stop")
        ),
        "strict margin or tie control",
    )
    print(
        f"{len(failures)} strict losses, minimum smooth gap at least {floor / 1e6:.6f}", flush=True
    )

    compare_paths(folder, actors, data)
    compare(folder, info, costs)
    units(folder, data, info)
    print(f"Verified {report['paths']:,} trajectories and {report['purchases']:,} purchases")
    print("760 group rows, 4 source-budget cells, 40 summaries, 40 cost splits, 36 contrasts.")


if __name__ == "__main__":
    import argparse

    from .__main__ import predict
    from .measurements import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "results/archival")
    verify(parser.parse_args().folder, *predict())
