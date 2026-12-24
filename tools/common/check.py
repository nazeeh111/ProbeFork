"""Verify a common-opening ceiling and the scores of two deployed policies.

Python standard library only. The problem and deployment come from the caller.
An untrusted proof contains two feasible trees and a refinement frontier.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import cache
from pathlib import Path


def require(ok, what):
    if not ok:
        raise ValueError(what)


def validate(problem):
    """Input format for paired binary menus with the same indexed action set."""
    require(type(problem) is dict and set(problem) == {"n", "budget", "columns"}, "problem")
    n, b, arms = problem["n"], problem["budget"], problem["columns"]
    require(type(n) is int and n > 0, "population")
    require(type(arms) is list and len(arms) == 2, "arm count")
    require(all(type(a) is list for a in arms) and len(arms[0]) == len(arms[1]), "menu widths")
    m = len(arms[0])
    require(type(b) is int and 1 <= b <= m, "horizon")
    require(all(type(c) is int and 0 <= c < 1 << n for a in arms for c in a), "column masks")
    return n, b, arms


def score_deployment(problem, paths):
    """Reject infeasible or clairvoyant paths before counting any successes."""
    n, b, arms = validate(problem)
    require(type(paths) is list and len(paths) == 2, "deployment")
    scores = []
    for columns, rows in zip(arms, paths, strict=True):
        require(type(rows) is list and len(rows) == n, "row count")
        choices = {}
        score = 0
        for i, seq in enumerate(rows):
            require(type(seq) is list and len(seq) == b, "action slots")
            live = (1 << n) - 1
            history = ()
            stopped = False
            for j in seq:
                require(type(j) is int and -1 <= j < len(columns), "action")
                if stopped:
                    require(j == -1, "resumed after stopping")
                    continue
                require(choices.setdefault(history, j) == j, "action depends on hidden information")
                if j < 0:
                    stopped = True
                    continue
                bit = columns[j] >> i & 1
                new = live & (columns[j] if bit else ~columns[j])
                require(0 < new < live, "repeated or uninformative purchase")
                live = new
                history += ((j, bit),)
            if all(live & c in (0, live) for c in columns):
                score += 1
        scores.append(score)
    return scores


def _tree_score(columns, b, state, branch, *, root=False):
    """A feasible lower witness. Only a forced first action may be constant."""
    if branch is None:
        require(not root, "missing shared purchase")
        return state.bit_count() if all(state & c in (0, state) for c in columns) else 0
    require(b and state and type(branch) is list and len(branch) == 3, "tree")
    j, no, yes = branch
    require(type(j) is int and 0 <= j < len(columns), "tree action")
    on = state & columns[j]
    require(root or 0 < on < state, "wasted tree purchase")
    return _tree_score(columns, b - 1, state ^ on, no) + _tree_score(columns, b - 1, on, yes)


def _bound(counts, h, packing):
    """Use a leaf bound, optionally tightened by sets of disjoint rivals."""
    capacity = 1 << h
    weights = sorted(counts.values(), reverse=True)
    total = sum(weights)
    simple = total if len(weights) <= capacity else sum(weights[: capacity - 1])
    if not packing or not h or len(counts) <= h + 1:
        return simple

    forced = set()
    groups = []
    for w in counts:
        other = sorted(counts.keys() - {w}, key=lambda t: ((w ^ t).bit_count(), t))
        taken = 0
        rival = set()
        for t in other:
            if not (w ^ t) & taken:
                rival.add(t)
                taken |= w ^ t
        if len(rival) > h:
            forced.add(w)
            groups.append(rival)
    if not forced:
        return simple

    # None of the forced centers can be certified. Some leaf must mix
    # classes. In each group at most h rivals can be certified.
    eligible = counts.keys() - forced
    for rival in groups:
        outside = [counts[t] for t in eligible - rival]
        inside = sorted((counts[t] for t in eligible & rival), reverse=True)[:h]
        simple = min(simple, sum(sorted(outside + inside, reverse=True)[: capacity - 1]))
    return simple


def check(problem, proof):
    """Return the verified integer interval for the best common opening.

    Malformed evidence raises ValueError. Replacing a subtree by its local
    bound cannot justify an unsupported strict win.
    """
    n, b, arms = validate(problem)
    full = (1 << n) - 1
    require(type(proof) is dict and set(proof) == {"trees", "expand", "packing"}, "proof")
    trees, expand, packing = proof["trees"], proof["expand"], proof["packing"]
    require(type(packing) is bool, "bound mode")
    require(type(trees) is list and len(trees) == 2, "witness pair")
    lower = sum(_tree_score(c, b, full, t, root=True) for c, t in zip(arms, trees, strict=True))
    require(trees[0][0] == trees[1][0], "incompatible witnesses")
    require(type(expand) is list, "refinement entries")
    wanted = set()
    for entry in expand:
        require(
            type(entry) is list and len(entry) == 3 and all(type(x) is int for x in entry),
            "refinement syntax",
        )
        a, depth, state = entry
        require(0 <= a < 2 and 1 <= depth < b and 0 < state <= full, "refinement bounds")
        wanted.add((a, depth, state))
    require(len(wanted) == len(expand), "duplicate refinement")
    words = [
        [sum((c >> i & 1) << j for j, c in enumerate(cols)) for i in range(n)] for cols in arms
    ]
    seen = set()

    @cache
    def upper(a, h, state):
        if not state:
            return 0
        counts = Counter(word for i, word in enumerate(words[a]) if state >> i & 1)
        if len(counts) == 1:
            return state.bit_count()
        if not h:
            return 0
        key = (a, h, state)
        if key not in wanted:
            return _bound(counts, h, packing)
        seen.add(key)
        branches = set()
        for c in arms[a]:
            on = state & c
            if on and on != state:
                branches.add(min(on, state ^ on))
        return max(upper(a, h - 1, s) + upper(a, h - 1, state ^ s) for s in branches)

    bounds = []
    for j in range(len(arms[0])):
        bounds.append(
            sum(upper(a, b - 1, s) for a, c in enumerate(arms) for s in (c[j], full ^ c[j]))
        )
    require(seen == wanted, "unreachable or terminal refinement")
    require(lower <= max(bounds), "contradictory certificate")
    out = {
        "lower": lower,
        "upper": max(bounds),
        "by_action": bounds,
        "expanded": len(seen),
        "visited": upper.cache_info().currsize,
    }
    upper.cache_clear()
    return out


def verdict(problem, paths, proof):
    scores = score_deployment(problem, paths)
    certified = check(problem, proof)
    bottom = sum(scores) - certified["upper"]
    top = sum(scores) - certified["lower"]
    status = "strict_win" if bottom > 0 else "no_win" if top <= 0 else "unknown"
    return {
        "scores": scores,
        "denominator": 2 * problem["n"],
        "gain_interval": [bottom, top],
        "verdict": status,
        "common": certified,
    }


def _only_unique(items):
    d = dict(items)
    require(len(d) == len(items), "duplicate JSON key")
    return d


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"), object_pairs_hook=_only_unique)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem")
    parser.add_argument("paths")
    parser.add_argument("proof")
    args = parser.parse_args()
    print(json.dumps(verdict(load(args.problem), load(args.paths), load(args.proof)), indent=2))
