"""Structural diagnostics and post hoc policies for these paired supports only.

The online rule accepts one menu and the history. The ceiling calculation
is separate and uses all labeled forced values in the finite population.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from fractions import Fraction
from io import StringIO
from itertools import combinations

from . import check, read
from .audit import FULL, TESTS, cells, odd_openings, singleton_rows


def summary(words):
    """One public response support, in integer word order of the caller's choice."""
    margins = tuple(sum((z >> i) & 1 for z in words) for i in TESTS)
    small = tuple(min(x, len(words)-x) for x in margins)
    drop = tuple(len(singleton_rows(cells(words, FULL ^ (1 << i)))) for i in TESTS)
    early = any(singleton_rows(cells(words, (1 << a) | (1 << b)))
                for a, b in combinations(TESTS, 2))
    return small, drop, early


def split(words, i):
    left, right = [], []
    for w in words:
        (right if w & (1 << i) else left).append(w)
    return left, right


def after_one(live):
    """Successes possible with one test left, charged on every unresolved name."""
    if len(live) < 2:
        return len(live), 0
    wins = max(sum(len(c) == 1 for c in split(live, j)) for j in TESTS)
    return wins, -len(live)


def choose(words, history=(), reverse=False, rule="pair"):
    """Use one fixed-statistic shortcut and plan exactly after its opening.

    The caller supplies the 34 seven-bit response words of one released
    menu, with no pairing or role labels. History contains (test, answer)
    pairs. Set reverse to use decreasing test indices to break ties.
    """
    check(len(words) == len(set(words)) == 34 and
          all(type(w) is int and 0 <= w <= FULL for w in words), "expected 34 distinct words")
    check(rule in ("pair", "odd", "screen") and len(history) <= 3, "policy arguments")
    live = words
    tested = set()
    for i, answer in history:
        check(type(i) is int and i in TESTS and type(answer) is int
              and answer in (0, 1) and i not in tested, "bad history")
        tested.add(i)
        live = split(live, i)[answer]
        check(live, "impossible history")
    if len(history) >= 3 or len(live) <= 1:
        return None
    order = TESTS[::-1] if reverse else TESTS

    def second(j):
        low, high = map(after_one, split(live, j))
        return low[0]+high[0], low[1]+high[1]

    if not history:
        small, drop, early = summary(words)
        e = drop.index(min(drop))
        check(min(drop) == 6 and drop.count(6) == 1 and small[e] == 16, "slot signature")
        if rule == "pair" and early:
            return e
        if rule == "screen":
            # Simulate e with both possible continuations before committing.
            total = 0
            for branch in split(words, e):
                total += max(sum(after_one(cell)[0] for cell in split(branch, j)) for j in order)
            if total == 4:
                return e
        eligible = odd_openings(words)
        return next(i for i in order if i in eligible)
    legal = [j for j in order if all(split(live, j))]
    if len(history) == 1:
        return max(legal, key=second)
    return max(legal, key=lambda i: sum(len(x) == 1 for x in split(live, i)))


def replay(words, rule, reverse):
    """Count every target once, keeping targets with identical histories together."""
    def run(live, path):
        test = choose(words, path, reverse, rule)
        if test is None:
            return int(len(live) == 1), 0, None
        branches = split(live, test)
        check(all(branches), "constant controlled test")
        a, b = [run(group, (*path, (test, x))) for x, group in enumerate(branches)]
        return a[0]+b[0], a[1]+b[1]+len(live), test

    return run(words, ())


def descriptors(small, drop, early):
    odd = [n % 2 for n in small]
    slot = [x == 6 for x in drop]
    return {
        "marginal": tuple(small),
        "omission": tuple(drop),
        "odd_slot": tuple(zip(odd, slot, strict=True)),
        "marginal_slot": tuple(zip(small, slot, strict=True)),
        "odd_slot_any_pair": tuple(zip(odd, slot, [early]*7, strict=True)),
        "marginal_omission": tuple(zip(small, drop, strict=True)),
    }


def run(ledger):
    lines = csv.DictReader(StringIO(ledger.decode("ascii")), delimiter="\t")
    score = defaultdict(lambda: defaultdict(Counter))
    strata = defaultdict(Counter)
    reports = {rule: {"equal": Counter(), "different": Counter()}
               for rule in ("pair", "odd", "screen")}
    signature_sizes = Counter()
    counts = {"equal": Counter(), "different": Counter()}
    for rec in read():
        group = "equal" if rec.left == rec.right else "different"
        a, b = rec.arms()[:2]
        hint = summary(a)
        check(hint == summary(b), "shortcut changes a common statistic")
        small, drop, early = hint
        check(drop[6] == 6 and min(drop[:6]) > 6 and small[6] == 16, "unique slot")
        check([j for j in TESTS if small[j] % 2] == [1, 2], "odd role")
        counts[group]["pair_winner" if early else "no_pair_winner"] += 1
        signature_sizes[min(drop[:6])] += 1
        q = []
        costs = []
        for letter in ("A", "B"):
            line = next(lines)
            check((int(line["draw"]), line["arm"]) == (rec.draw, letter), "wrong side")
            q.append([int(line[f"q{i}"]) for i in TESTS])
            costs.append([int(line[f"continue{i}"]) for i in TESTS])
        scores = [x+y for x, y in zip(*q, strict=True)]
        for kind, signal in descriptors(*hint).items():
            key = tuple(sorted(signal))
            strata[kind][key, group] += 1
            # All occurrences of the same descriptor are interchangeable
            # under uniform test permutations. Average before maximizing.
            for j, item in enumerate(signal):
                score[kind][key][item] += Fraction(scores[j], signal.count(item))
        for rule, groups in reports.items():
            stats = groups[group]
            for reverse in (False, True):
                chosen = []
                for arm, words in enumerate((a, b)):
                    wins, spent, j = replay(words, rule, reverse)
                    check((wins, spent) == (q[arm][j], costs[arm][j]), "policy trace")
                    stats["wins"] += wins
                    stats["purchases"] += spent
                    chosen.append(j)
                stats["opening_switches"] += int(chosen[0] != chosen[1])
                stats["both_optimal"] += int(all(q[side][j] == max(q[side])
                                                  for side, j in enumerate(chosen)))
        # Independent permutations and inversions preserve the two roles.
        for words in (a, b):
            flipped = [w ^ (rec.draw % 128) for w in words[::-1]]
            check(summary(flipped) == hint, "orientation changed summary")

    report = {}
    for kind, bins in score.items():
        total = sum(max(records.values()) for records in bins.values())
        report[kind] = dict(signatures=len(bins), optimum_count=str(total),
                            stratum_correct=sum(max(strata[kind][k, v] for v in counts) for k in bins))
    for groups in reports.values():
        groups["all"] = groups["equal"] + groups["different"]
    check(next(lines, None) is None, "unexpected extra forced values")
    return dict(omission_runner_up={str(k): v for k, v in signature_sizes.items()},
                two_test_winner=counts, shared_descriptor_limits=report, two_priority_totals=reports)
