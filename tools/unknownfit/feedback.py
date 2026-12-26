"""Exact information and reward tradeoff for a hidden fixture across fresh visits.

This is a separate finite experiment derived from a training circuit. The
controller knows the two candidate fixtures, and receives no direct signal
identifying the installed one. The terminal evaluator reports only flags.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from pathlib import Path

from . import require
from .witness import TESTS, WORLDS, compile_pair, live, scores, split, systems, verify


def leaf(a, b, x, y):
    """Sum of specimen wins over both fixtures, plus mass distinguished in each."""
    left, right = scores(a, x), scores(b, y)
    require(len(x) == len(y), "different likelihoods")
    require(left[1:] == right[1:], "Assisted or Joint reveals a fixture")
    return left[0]+right[0], len(x) if left[0] != right[0] else 0


def families(a, b):
    @cache
    def policies(x, y, remaining, may_stop):
        tally = Counter()
        examples = {}
        if remaining:
            for test in TESTS:
                a0, a1 = split(a, x, test)
                b0, b1 = split(b, y, test)
                require((len(a0), len(a1)) == (len(b0), len(b1)), "choice changes legality")
                if not (a0 and a1):
                    continue
                n0, t0 = policies(a0, b0, remaining-1, may_stop)
                n1, t1 = policies(a1, b1, remaining-1, may_stop)
                for (r, d), (s, e) in product(n0, n1):
                    pair = (r+s, d+e)
                    tally[pair] += n0[r, d]*n1[s, e]
                    if pair not in examples:
                        examples[pair] = [test, t0[r, d], t1[s, e]]
        if not tally or may_stop:
            pair = leaf(a, b, x, y)
            tally[pair] += 1
            examples.setdefault(pair, None)
        return tally, examples
    return policies


def batch(a, b, tests):
    counts = []
    for readings in product((0, 1), repeat=len(tests)):
        record = tuple(zip(tests, readings, strict=True))
        counts.append(leaf(a, b, live(a, record), live(b, record)))
    return tuple(map(sum, zip(*counts, strict=True)))


def nondominated(points):
    return sorted([r, d] for r, d in points
                  if not any(s >= r and e >= d and s+e > r+d for s, e in points))


def replay(a, b, tree):
    """Run every underlying world and compare observable transcript frequencies."""
    tables = []
    for panel in (a, b):
        law = defaultdict(Counter)
        for truth in WORLDS:
            state, history, node = list(WORLDS), [], tree
            while node is not None:
                j = node[0]
                require(len(history) < 3 and {panel[w][j] for w in state} == {0, 1},
                        "illegal certificate test")
                outcome = panel[truth][j]
                history.append((j, outcome))
                state = [w for w in state if panel[w][j] == outcome]
                node = node[1+outcome]
            require(len(history) == 3 or len({panel[w] for w in state}) == 1, "early stop")
            specimen = all(w % 16 == truth % 16 for w in state)
            assisted = sum(w//16 == truth//16 for w in state) == 1
            joint = all(panel[w] == panel[truth] for w in state)
            law[tuple(history)][specimen, assisted, joint] += 1
        tables.append(law)
    require(tables[0].keys() == tables[1].keys(), "observable transcript support")
    reward, difference = [0, 0], 0
    for history in tables[0]:
        distributions, public = [], []
        for i, table in enumerate(tables):
            report = table[history]
            counts = Counter()
            flags = set()
            for (hit, helped, collapsed), n in report.items():
                counts[helped, collapsed] += n
                flags.add(hit)
                reward[i] += hit*n
            require(len(flags) == 1, "Specimen flag not determined by history")
            distributions.append(counts)
            public.append(flags.pop())
        require(distributions[0] == distributions[1], "observable auxiliary law")
        if public[0] != public[1]:
            difference += sum(distributions[0].values())
    return reward, difference


def repeated(frontier):
    """Check exact finite-horizon values in units of expected cumulative successes."""
    loss = Fraction(0)
    samples = []
    for n in range(1, 33):
        loss = min(24-c + Fraction(32-d, 32)*loss for c, d in frontier)
        actual = Fraction(24*n-loss, 64)
        expected = Fraction(3*n, 8) - (1-Fraction(7, 8)**n)/2
        require(actual == expected, "repeated exploration value", n)
        if n in (1, 2, 3, 4, 8, 16, 32):
            samples.append({"visits": n, "specimen_feedback": str(actual),
                            "auxiliary_feedback": str(Fraction(5*n, 16))})
    return samples


def compute():
    source = verify()
    require(max(source["forced_original"]) == max(source["forced_alternate"]) == 12,
            "known fixture value")
    a, b = map(compile_pair, systems())
    policies = families(a, b)
    ordered = []
    for h in (1, 2, 3):
        scores_by_batch = [(list(tests), batch(a, b, tests)) for q in range(h+1)
                           for tests in combinations(TESTS, q)]
        best, (_, fixed) = max(scores_by_batch, key=lambda item: item[1][1])
        regular, _ = policies(WORLDS, WORLDS, h, False)
        optional, _ = policies(WORLDS, WORLDS, h, True)
        best_regular = max(d for c, d in regular)
        best_optional = max(d for c, d in optional)
        ordered.append({"budget": h, "adaptive": best_regular,
                        "optional_stop": best_optional, "fixed": fixed, "first_best_batch": best})
    regular, witnesses = policies(WORLDS, WORLDS, 3, False)
    optional, _ = policies(WORLDS, WORLDS, 3, True)
    frontier = nondominated(regular)
    require(frontier == nondominated(optional) == [[18, 6], [20, 4]], "different frontier")
    require(max(c for c, _ in regular) == source["common_tree"], "common utility")
    certificates = []
    for point in ((20, 0), (20, 4), (18, 6)):
        template = witnesses[point]
        reward, difference = replay(a, b, template)
        require((sum(reward), difference) == point, "incorrect tree", point)
        certificates.append({"specimen_wins": reward, "distinguished": difference, "tree": template})
    pairs = sorted(set(regular) | set(optional))
    records = [{"wins": c, "distinguished": d, "mandatory": regular[c, d],
                "optional": optional[c, d]} for c, d in pairs]
    policies.cache_clear()
    return {
        "source": source["source"], "information_by_budget": ordered,
        "mandatory_trees": sum(regular.values()), "optional_trees": sum(optional.values()),
        "frontier": frontier, "terminal_statistics": records,
        "witnesses": certificates, "cumulative_values": repeated(frontier),
    }


def cross_check(report, path):
    """Compare grouped dynamic-program counts with the direct C++ enumeration."""
    facts = verify()
    entries = []
    for j in TESTS:
        entries.append(("opening", j, facts["forced_original"][j], facts["forced_alternate"][j],
                        facts["forced_same_tree"][j]))
    for row in report["information_by_budget"]:
        entries.append(("budget", row["budget"], row["adaptive"],
                        row["optional_stop"], row["fixed"]))
    for row in report["terminal_statistics"]:
        entries.append(("trees", row["wins"], row["distinguished"],
                        row["mandatory"], row["optional"]))
    encoded = "".join("\t".join(map(str, row)) + "\n" for row in entries)
    require(path.read_text(encoding="utf8") == encoded, "enumeration disagreement", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--enumeration", type=Path,
                        help="table emitted by the standalone C++ checker")
    args = parser.parse_args()
    observed = compute()
    if not args.emit:
        expected = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(observed == expected, "changed feedback observations")
        cross_check(observed, Path(__file__).with_suffix(".tsv"))
    if args.enumeration is not None:
        cross_check(observed, args.enumeration)
    print(json.dumps(observed, indent=2, sort_keys=True))
