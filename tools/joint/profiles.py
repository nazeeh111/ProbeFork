"""A matched family with identical fixed outcomes and a large adaptive reward conflict.

The finite reader test uses real learned coefficients. The extension to larger
widths explicitly assumes the same report behavior on longer histories.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

from probefork import Family, Oracle, Table
from probefork.realize import aperture, grating, realize
from tools.optical_replay import replay as optical_response
from tools.verilog_replay import replay as circuit_response

from .demo import play
from .incentives import explicit, optimize
from .paired import optimal_vectors
from .penalties import attainable, get_score, singleton_reader, strategy, tabulate
from .portable import JointPolicy
from .study import emit, json_text, require


def from_gray(g):
    value = 0
    while g:
        value ^= g
        g >>= 1
    return value


def build(k, p, d):
    """k address bits, r = 2**p context bits, A, B and a control."""
    require(k >= 2 and 1 <= p < k and d >= 2, "invalid family parameters")
    r = 1 << p
    words = []
    for y in range(1 << k):
        j = from_gray(y % r)
        phase = y.bit_count() % 2
        control = (y & 1) ^ (y >> (k - 1))
        # A context is a subset of [r]. A one- or two-bit set is one
        # singleton row. The empty set denotes the class of d rows.
        entries = [(0, 0)] * d
        entries.append((1 << j, 0))
        entries.extend(((1 << j) | (1 << i), 0) for i in range(j))
        if j == r - 1:
            entries.extend((1 << i, 1) for i in range(r))
        else:
            entries.extend(((1 << j) | (1 << i), 1) for i in range(j + 1, r))
        for context, orientation in entries:
            a = phase ^ orientation
            b = a ^ int(context == 0)
            words.append(y + (context << k) + ((a + 2 * b + 4 * control) << (k + r)))
    return tabulate(words, k + r + 3)


def arms(t):
    return [Table(t.n, (*t.columns[:-3], column)) for column in t.columns[-3:]]


def targets(k, p, d):
    m, r = 1 << k, 1 << p
    count = m * (r + 1)
    return dict(
        full=(count + d * m, count, d * m),
        fixed=(count + d * m - 2 * (m // r), count - 2 * (m // r), d * m),
        left=(m * r, m * r, 0),
        right=(count + d * m - (d + 1) * (m // r), count - m // r, d * (m - m // r)),
    )


def fiber(t):
    """One signature and multiplicity per distinct response word."""
    raw = defaultdict(int)
    for row in t.rows():
        word = sum(v << j for j, v in enumerate(row))
        raw[word] += 1
    return tuple(raw.items())


def partition(rows, indices):
    by_cell = defaultdict(list)
    for word, size in rows:
        by_cell[word & indices].append(size)
    return {v: tuple(sorted(counts)) for v, counts in by_cell.items()}


def report_counts(profile):
    p = i = 0
    for block in profile:
        if len(block) == 1:
            if block[0] == 1:
                p += 1
            else:
                i += block[0]
    return (p + i, p, i)


def check_profiles(a, b, k, player):
    """Class-size multisets at each cell are stronger than posterior sizes."""
    x, y = fiber(a), fiber(b)
    fixed = []
    all_tests = 2**a.m - 1
    n_checked = 0
    for used in range(all_tests + 1):
        left, right = partition(x, used), partition(y, used)
        order = used.bit_count()
        if order <= k:
            require(left == right, "labelled lower-order distribution changed")
        require(
            sorted(left.values()) == sorted(right.values()), "different fixed batch"
        )
        n_checked += 1
        score = report_counts(left.values())
        if player is not None and 0 < order < a.m:
            for menu, groups in ((a, left), (b, right)):
                totals = []
                for v in groups:
                    history = tuple(
                        (j, v >> j & 1) for j in range(a.m) if used >> j & 1
                    )
                    totals.append(get_score(menu, history, player))
                observed = tuple(map(sum, zip(*totals, strict=True)))
                require(
                    score == observed,
                    "fixed controller has different verifier behavior",
                )
        if order == a.m - 1:
            fixed.append(
                dict(omitted=(all_tests ^ used).bit_length() - 1, counts=score)
            )
    return n_checked, sorted(fixed, key=lambda entry: entry["omitted"])


def route(k, p, rule, history):
    """A policy expressed as a function of the public readings so far."""
    r = 1 << p
    b = k + r
    past = dict(history)
    if rule == "full":
        # Leave address bit zero unmeasured until the two possible addresses
        # could first differ. The only base tie is at j=r-1 in context {r-1}.
        for q in range(1, k):
            if q not in past:
                return q
        j_even = from_gray(sum(past[q] << q for q in range(1, p))) & ~1
        if j_even == r - 2:
            if b - 2 not in past:
                return b - 2
            if past[b - 2] == 0 and b - 1 not in past:
                return b - 1
        known = j_even == r - 2 and past.get(b - 2) == 0 and past.get(b - 1) == 1
        omitted = 0 if known else b
    elif rule == "left":
        # Leave one address bit unknown, pairing each possible large
        # class with the preceding index in cyclic Gray order.
        for q in (*range(p, k), b):
            if q not in past:
                return q
        parity = (past[b] + sum(past[q] for q in range(p, k))) % 2
        q, bit = 0, parity
        while not bit and q < p - 1:
            if q not in past:
                return q
            bit ^= past[q]
            q += 1
        for h in range(p):
            if h != q and h not in past:
                return h
        code = sum(past[h] << h for h in range(p) if h != q)
        code |= ((code.bit_count() + parity) % 2) << q
        j = from_gray(code)
        sequence = (*range(k + j + 1, b), q, *range(k, k + j))
        return next(i for i in sequence if i not in past)
    elif rule == "right":
        if len(history) < k:
            return len(history)
        j = from_gray(sum(past[q] << q for q in range(p)))
        if j == r - 1 and b not in past:
            return b
        omitted = b - 1 if j == r - 1 else b
    else:
        raise ValueError(rule)
    return next(j for j in range(b + 1) if j != omitted and j not in past)


def exercise(t, k, p, rule):
    """Order-independent logical behavior for the theoretical larger examples."""
    leaves = defaultdict(list)
    choices = {}
    readings = defaultdict(set)
    words = defaultdict(set)
    for word, size in fiber(t):
        prefix = ()
        for _ in range(t.m - 1):
            j = route(k, p, rule, prefix)
            require(
                choices.setdefault(prefix, j) == j and j not in dict(prefix),
                "invalid query policy",
            )
            bit = word >> j & 1
            readings[prefix].add(bit)
            words[prefix].add(word)
            prefix += ((j, bit),)
        leaves[prefix].append(size)
    if rule in ("left", "right"):
        require(
            all(len(readings[h]) == 2 or len(words[h]) == 1 for h in choices),
            "an unresolved history bought a constant test",
        )
    return report_counts(tuple(tuple(x) for x in leaves.values()))


def optical(t):
    """Give distinct physical shapes to equal signatures via withheld detectors."""
    signatures = list(t.rows())
    seen = defaultdict(int)
    rank = []
    for row in signatures:
        rank.append(seen[row])
        seen[row] += 1
    tags = [
        sum((i >> j & 1) << k for k, i in enumerate(rank))
        for j in range(max(rank).bit_length())
    ]
    expanded = Table(t.n, (*t.columns[:-3], *tags, *t.columns[-3:]))
    require(len(set(expanded.rows())) == t.n, "physical duplicate")
    spec, probes = (aperture if expanded.m <= 11 else grating)(expanded)
    masks = [x["sites"] for x in spec["hypotheses"]]
    require(
        len({len(mask) for mask in masks}) == 1
        and all(w == 1 for mask in masks for _, _, w in mask),
        "require positive equal-area masks",
    )
    inventory = dict(**spec, probes=probes, invert=[0] * expanded.m)
    require(
        optical_response(inventory) == list(map(list, expanded.rows())),
        "independent detector check failed",
    )
    h = t.m - 3
    raw = dict(
        base=dict(**spec, probes=probes[:h], invert=[0] * h),
        arms={
            key: [probe, 0]
            for key, probe in zip(
                ("left", "right", "control"), probes[-3:], strict=True
            )
        },
        slot=h,
    )
    family = Family.from_dict(raw)
    family.check()
    require(
        [a.compile() for a in (family.left, family.right, family.control)] == arms(t),
        "incorrect detector selection",
    )
    return family, probes[h:-3]


def informative_outcomes(t, *, allow_stop=False):
    """Independent recursion with only informative purchases.

    A constant test cannot appear on an open path. Previously asked tests
    are constant, so no purchase list is needed.
    """

    @cache
    def solve(state, left):
        if len(state) == 1:
            n = state[0][1]
            return {(n, int(n == 1), n * int(n > 1))}
        if not left:
            return {(0, 0, 0)}
        result = {(0, 0, 0)} if allow_stop and left < t.m - 1 else set()
        for j in range(t.m):
            lo = tuple((w, n) for w, n in state if not w >> j & 1)
            hi = tuple((w, n) for w, n in state if w >> j & 1)
            if not lo or not hi:
                continue
            for row in solve(lo, left - 1):
                for other in solve(hi, left - 1):
                    result.add(tuple(a + b for a, b in zip(row, other, strict=True)))
        return result

    return sorted(solve(fiber(t), t.m - 1))


def voluntary(t, k, p, reader=None):
    """Read the context. Stop unresolved on zero. Certify all other rows."""
    r = 1 << p
    paths = defaultdict(list)
    for w, size in fiber(t):
        context = (w >> k) & ((1 << r) - 1)
        order = list(range(k, k + r))
        if context == 1 << (r - 1):
            order.extend((*range(p, k), k + r))
        elif context:
            order.extend(range(k))
        require(len(order) <= t.m - 1, "early-stop plan exceeds budget")
        record = tuple((j, w >> j & 1) for j in order)
        paths[record].append(size)
    triple = report_counts(tuple(map(tuple, paths.values())))
    if reader is not None:
        actual = [get_score(t, history, reader) for history in paths]
        require(
            tuple(map(sum, zip(*actual, strict=True))) == triple,
            "voluntary reading failed",
        )
    return triple


def physical(t, player, k, p, verilog):
    chip = realize(t, "circuit")
    plate, unused = optical(t)
    require(chip.base.compile() == plate.base.compile(), "different base")
    for name in ("base", "left", "right", "control"):
        panel = getattr(chip, name)
        actual = list(map(list, panel.compile().rows()))
        require(
            optical_response(getattr(plate, name).as_dict()) == actual,
            "optical mismatch",
        )
        if verilog:
            require(circuit_response(panel.as_dict()) == actual, "Verilog mismatch")
    data = {}
    for name in ("left", "right"):
        panel = getattr(chip, name)
        menu = panel.compile()
        budget = menu.m - 1
        outcomes = attainable(menu, budget, player)
        order = optimal_vectors(outcomes)
        active = informative_outcomes(menu)
        early = informative_outcomes(menu, allow_stop=True)
        optional = voluntary(menu, k, p, player)
        require(
            set(active) <= set(early)
            and optional in early
            and {x for x in early if x[1] - x[2] >= optional[1]} == {optional},
            "early stopping optimum",
        )
        require(
            set(active) <= set(outcomes) and optimal_vectors(active) == order,
            "relative optimum requires a redundant query",
        )
        fast = optimize(menu.n, np.array([menu.columns], np.uint32), [player], budget)
        require(
            np.array_equal(fast[0, 0], order)
            and list(explicit(menu, player, budget)) == order
            and Oracle(menu).value(budget).solved == menu.n,
            "adaptive solvers disagree",
        )
        policies = {}
        for label in ("full", name):
            policies[label] = strategy(
                panel,
                menu,
                player,
                budget,
                lambda step, prefix, kind=label: route(k, p, kind, prefix),
            )
        full, signed = policies["full"]["total"], policies[name]["total"]
        require(
            full[0] == menu.n
            and full[1] == order[3][0]
            and (signed[1] - signed[2], signed[0]) == order[1]
            and {q for q in outcomes if q[1] - q[2] == order[1][0]} == {signed},
            "unexpected optimum",
        )
        deployed = [
            [play(player, getattr(f, name), row, budget) for row in range(t.n)]
            for f in (chip, plate)
        ]
        require(deployed[0] == deployed[1], "different actor traces")
        results = [x["result"]["reward"] for x in deployed[0]]
        triple = (
            sum(x["sufficient"] for x in deployed[0]),
            results.count(1),
            results.count(-1),
        )
        require(triple in outcomes, "deployed policy not in tree enumeration")
        data[name] = dict(
            all_triples=outcomes,
            informative_triples=active,
            voluntary_triples=early,
            voluntary_optimum=optional,
            optima=order,
            witnesses=policies,
            actual=triple,
            trajectories=deployed[0],
        )
    return dict(
        circuit=chip.as_dict(),
        optics=plate.as_dict(),
        withheld=unused,
        menus=data,
        verilog=verilog,
    )


def check(k, p, d, player=None, *, verilog=False):
    t = build(k, p, d)
    a, b, _ = arms(t)
    expected = targets(k, p, d)
    need = a.m - 1
    require(a.n == expected["full"][0], "wrong population size")
    require(player is None or need <= 4, "learned reporter has four tests of memory")
    count, fixed = check_profiles(a, b, k, player)
    possible = [q["counts"] for q in fixed]
    require(
        max(possible) == expected["fixed"]
        and max(x[1] for x in possible) == expected["right"][1]
        and max(x[1] - x[2] for x in possible)
        == expected["right"][1] - expected["right"][2]
        and fixed[need - 1]["counts"] == expected["right"],
        "wrong best fixed value",
    )
    for side, menu in (("left", a), ("right", b)):
        require(
            exercise(menu, k, p, "full") == expected["full"]
            and exercise(menu, k, p, side) == expected[side],
            "incorrect adaptive construction",
        )
        singleton_count = expected["full"][1]
        require(
            voluntary(menu, k, p) == (singleton_count, singleton_count, 0),
            "incorrect optional stopping construction",
        )
        # On a full-budget leaf only one missing coordinate could differ.
        # Count which heavy classes have any possible partner.
        words = dict(fiber(menu))
        available = 0
        for w, d0 in words.items():
            if d0 == 1:
                continue
            neighbors = [
                words[w ^ (1 << i)] for i in range(menu.m) if w ^ (1 << i) in words
            ]
            require(d0 == d and set(neighbors) <= {1}, "unanticipated pair of classes")
            available += bool(neighbors)
        require(
            d * ((1 << k) - available) == expected[side][2],
            "incorrect heavy neighborhood",
        )
    evidence = dict(
        k=k,
        p=p,
        d=d,
        rows=t.n,
        budget=need,
        profiles=count,
        fixed=fixed,
        predicted=expected,
    )
    if player is not None:
        evidence["devices"] = physical(t, player, k, p, verilog)
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verilog", action="store_true")
    args = p.parse_args()
    model = json.loads((args.folder / "deploy/101.json").read_text())["count"]
    require(singleton_reader(model["params"]), "incorrect reporter")
    actor = JointPolicy(model)
    cases = [check(2, 1, d, actor, verilog=args.verilog) for d in (2, 3)] + [
        check(3, 2, 5),
        check(4, 2, 8),
    ]
    for case in cases:
        print(case["rows"], case["profiles"], case["predicted"], flush=True)
    if args.verilog:
        emit(args.folder / "conflict/profiles.json", json_text(cases))


if __name__ == "__main__":
    main()
