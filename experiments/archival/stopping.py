"""Exploratory price of further measurements after the public outcome is fixed."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from probefork import UnknownOracle, indices
from .analyze import table
from .evaluate import DATA, OUT, PAIRS, digest, rebuild, require, seal


def after(oracle, feasible, budget, trace):
    """Partition excess purchases by the first state that settles the outcome."""
    result = Counter(trials=32, purchases=sum(trace["spent"]))

    def visit(s, node, left):
        if oracle.now(s):
            why = "proved"
        elif s & feasible == 0:
            why = "impossible"
        elif oracle.value(left, s).solved == 0:
            why = "deadline"
        else:
            if left and (j := trace["tree"][node]) >= 0:
                yes = s & oracle.table.columns[j]
                visit(s ^ yes, 2*node+1, left-1)
                visit(yes, 2*node+2, left-1)
            return
        require((trace["public"] & s) == (s if why == "proved" else 0), "changed verdict")
        for w in indices(s):
            extra = trace["spent"][w]-(budget-left)
            require(extra >= 0, "negative price")
            result[why] += extra

    visit(oracle.table.full, 0, budget)
    return result


def analyze(folder):
    totals = defaultdict(Counter)
    with gzip.open(folder/"replay.jsonl.gz", "rt") as replay:
        for domain, expected in PAIRS.items():
            path = DATA/f"{domain}-paired.jsonl.gz"
            require(digest(path) == expected, "data drift")
            designs = Counter()
            with gzip.open(path, "rt") as original:
                for line in original:
                    row, saved = json.loads(line), json.loads(next(replay))
                    require(row["id"] == saved["id"], "design drift")
                    designs[row["group"]] += 1
                    oracle = UnknownOracle(rebuild(row), target="specimen")
                    feasible = sum(s for s in oracle.table.blocks if oracle.now(s))
                    for h in (3, 4):
                        run = saved["runs"][str(h)]
                        costs = [after(oracle, feasible, h, t) for t in run["traces"]]
                        for label, i in run["lookup"].items():
                            totals[domain, h, label.split("-")[0]].update(costs[i])
            require(set(designs.values()) == {4}, "group weights must remain equal")
        require(not replay.read(), "extra records")
    output = []
    for (domain, h, method), t in sorted(totals.items()):
        extra = t["proved"]+t["impossible"]+t["deadline"]
        require(method != "public" or extra == 0, "public oracle overpayment")
        output.append(dict(domain=domain, budget=h, policy=method, trials=t["trials"],
                           purchases=t["purchases"], proved=t["proved"],
                           impossible=t["impossible"], deadline=t["deadline"],
                           remaining=t["purchases"]-extra))
    return table(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    seal(args.folder/"stopping.csv", analyze(args.folder), args.check)
    print("Public outcomes preserved on both archives.")
