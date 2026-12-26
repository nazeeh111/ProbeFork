"""Replay and certify two optional-stopping controls. Standard library only."""

import argparse
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from .bounds import FULL, STOP, UNIT, require, solve
from .records import PLANNED, catalog, labels, optical


def select(rows, runs):
    """Exploratory selection using archived fixed priorities, before tie sensitivity."""
    all_gaps, strict = {}, {}
    for i, row in enumerate(rows):
        values = [runs[d][i] for d in PLANNED]
        base, two, four, end = [x["wins"] for x in values]
        optimum = sum(map(max, row["forced"]))
        all_gaps[i] = base - two
        a, b, c, e = [tuple(arm["tree"][0] for arm in x["arms"]) for x in values]
        if (
            base == end == optimum
            and two == four
            and a == e
            and b == c
            and b[0] == b[1]
            and not set(a) & set(b)
        ):
            strict[i] = base - two
    groups = {}
    for name, scores in (("largest", all_gaps), ("both", strict)):
        best = max(scores.values())
        maximizers = [i for i in scores if scores[i] == best]
        groups[name] = {"drop": best, "selected": maximizers[0], "ties": maximizers}
    require([group["selected"] for group in groups.values()] == [298, 20], "different witnesses")
    return groups


def tree(cols, decisions, priority):
    actions = [-1] * 7

    def build(mask, h, node):
        if not h:
            return
        winners = decisions[mask, h][1]
        if STOP not in winners:
            j = next(j for j in priority if j in winners)
            actions[node] = j
            yes = cols[j] & mask
            build(mask ^ yes, h - 1, 2 * node + 1)
            build(yes, h - 1, 2 * node + 2)

    build(FULL, 3, 0)
    return tuple(actions)


def replay(cols, actions, weights, d):
    live, cost, positive, wins = [], [], [], 0
    a, b, c = weights
    for world in range(32):
        node, mask, used = 0, FULL, 0
        while used < 3 and actions[node] >= 0:
            j = actions[node]
            reply = (cols[j] >> world) & 1
            mask &= cols[j] if reply else ~cols[j]
            node = 2 * node + 1 + reply
            used += 1
        n = ((mask & 65535) | (mask >> 16)).bit_count()
        k = d * mask.bit_count()
        positive.append(a + 2 * b * (k - n) + c * k > 0)
        live.append(mask)
        cost.append(used)
        wins += int(n == 1)
    return wins, {
        "tree": actions,
        "live": tuple(live),
        "spent": tuple(cost),
        "positive": tuple(positive),
    }


def analyze(row, orders, weights, records):
    columns = optical(row)
    result = {"id": row["id"], "priority": orders, "public": row["forced"], "points": []}
    for d in range(1, 17):
        pair = []
        certificates = []
        for index, cols in enumerate(columns):
            v, q, prices, choices, rounded = solve(weights, cols, d, False)
            flex, extra, _, free, flex_range = solve(weights, cols, d, True)
            require([prices[j] for j in range(7)] == row["forced"][index], "opening prices")
            require(
                flex == v and rounded == flex_range == (v.min_wins, v.max_wins),
                "stopping or rounding changes the endpoint",
            )
            require(
                all(
                    exact == numerical
                    for mapping in (choices, free)
                    for exact, numerical in mapping.values()
                ),
                "rounding changed a tie",
            )
            best = choices[FULL, 3][0]
            require(free[FULL, 3][0] == best and v.min_cost == v.max_cost == 96, "cost or root")
            gap = min(v.score.low - x.score.high for j, x in extra.items() if j not in best)
            require(gap > UNIT, "insufficient root gap")
            cert = {
                "start": best,
                "wins": v.min_wins,
                "optimal_trees": v.trees,
                "gap_millionths": gap // UNIT,
            }
            if d in PLANNED:
                cert["opening_intervals"] = [
                    [q[j].score.low // UNIT, -(-q[j].score.high // UNIT)] for j in range(7)
                ]
                cert["cells"] = v.score.cells
                chosen = tree(cols, choices, orders)
                wins, trace = replay(cols, chosen, weights, d)
                require(trace == records[d]["arms"][index] and wins == v.min_wins, "trajectory")
                pair.append((cols, choices))
            certificates.append(cert)
        point = {"copies": d, "sides": certificates, "wins": sum(c["wins"] for c in certificates)}
        if d in PLANNED:
            require(
                records[d]["wins"] == point["wins"] and records[d]["purchases"] == 192,
                "recorded totals",
            )
            # One common permutation per design, used at every history on both arrangements.
            counts = Counter(
                tuple(tree(cols, mapping, p) for cols, mapping in pair)
                for p in permutations(range(7))
            )
            for actions in counts:
                for i in range(2):
                    wins, _ = replay(columns[i], actions[i], weights, d)
                    require(wins == certificates[i]["wins"], "priority effect")
            point["common_order_counts"] = sorted(counts.values())
            point["switch_orders"] = sum(count for (a, b), count in counts.items() if a[0] != b[0])
            require(sum(counts.values()) == 5040, "priority coverage")
        result["points"].append(point)
    return result


def run():
    weights, rows, priority = catalog()
    reports = {d: labels(d) for d in PLANNED}
    groups = select(rows, reports)
    cases = [
        analyze(rows[i], priority[i], weights, {d: reports[d][i] for d in PLANNED})
        for i in (298, 20)
    ]
    return {"selection": groups, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    evidence = json.dumps(run(), sort_keys=True, indent=2) + "\n"
    if args.print:
        print(evidence, end="")
    else:
        require(Path(__file__).with_name("evidence.json").read_text() == evidence, "receipt")
        for record in json.loads(evidence)["cases"]:
            print(record["id"], [p["wins"] for p in record["points"]])
