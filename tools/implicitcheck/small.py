"""All evidence patterns and all small instances, from independently constructed rows."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations

from probefork.implicit import (
    Implicit,
    ImplicitEpisode,
    explicit_starts,
    optimal_start_policy,
    start_counts,
)
from tools.highstarts.construction import rows

from . import ARMS, bounds, check, history, rejects, report_fields


def assignment_sweep(device, lookup, all_ranks):
    """Every subset and binary assignment, including the empty survivor sets."""
    m = device.m
    stats = Counter()
    for mask in range(1 << m):
        buckets = defaultdict(list)
        for name, word in lookup.items():
            buckets[word & mask].append(name)
        rest = [1 << j for j in range(m) if not mask & (1 << j)]
        answer = mask
        while True:
            readings = history(mask, answer)
            live = buckets[answer]
            n = len(live)
            stats["patterns"] += 1
            check(device.count(readings) == n, f"wrong cardinality on {readings}")
            if not n:
                stats["empty"] += 1
                rejects(device.branches, readings)
                rejects(device.prove, readings)
                rejects(device.unrank, 0, readings)
            else:
                splits = device.branches(readings)
                check(
                    set(splits) == {b.bit_length() - 1 for b in rest},
                    "used or missing action",
                )
                for bit in rest:
                    yes = sum(bool(lookup[name] & bit) for name in live)
                    check(splits[bit.bit_length() - 1] == (n - yes, yes), "branch count")
                stats["splits"] += len(splits)
                report = device.prove(readings)
                stats[report.verdict] += 1
                report_fields(report, readings, n, lookup.__getitem__)
                pure = len({lookup[name] for name in live}) == 1
                check(
                    device.verify(readings, report, budget=mask.bit_count())
                    and pure == (report.verdict != "unresolved"),
                    "incomplete or rejected certificate",
                )
                ranks = range(n) if all_ranks or not mask else sorted({0, n // 2, n - 1})
                for index in ranks:
                    check(device.unrank(index, readings) == live[index], "wrong conditional rank")
                stats["ranks"] += len(ranks)
            if answer == 0:
                break
            answer = (answer - 1) & mask
    check(stats["patterns"] == 3**m, "incomplete evidence sweep")
    if all_ranks:
        check(stats["ranks"] == device.n * (1 << m), "missing rank")
    return dict(stats)


def policy(device, lookup):
    """Compute Bellman values on explicit sets, then play every possible hidden name."""
    words = list(lookup.values())
    n, m, budget = len(words), device.m, device.order + 1
    columns = tuple(sum(1 << i for i, w in enumerate(words) if w & (1 << j)) for j in range(m))
    all_rows = (1 << n) - 1

    @cache
    def value(live, h):
        if live.bit_count() < 2:
            return live.bit_count()
        if not h:
            return 0
        return max(
            value(live & col, h - 1) + value(live & ~col, h - 1)
            for col in columns
            if 0 < live & col < live
        )

    forced = [value(all_rows & c, budget - 1) + value(all_rows ^ c, budget - 1) for c in columns]
    fixed = 0
    for probes in combinations(range(m), budget):
        mask = sum(1 << j for j in probes)
        cells = Counter(w & mask for w in words)
        fixed = max(fixed, sum(v == 1 for v in cells.values()))
    expected = bounds(device.order)
    check(fixed == expected["fixed"] and max(forced) == expected[device.arm], "wrong theorem value")
    wins = spent = 0
    choices = {}
    for index, name in enumerate(lookup):
        trial = ImplicitEpisode(device, name)
        view = trial.observe()
        live = all_rows
        while True:
            move = optimal_start_policy(view)
            check(choices.setdefault(view.history, move) == move, "hidden name altered policy")
            h = view.remaining
            if type(move) is not int:
                report_fields(move, view.history, live.bit_count(), lookup.__getitem__)
                result = trial.submit(move)
                success = int(live.bit_count() == 1)
                check(
                    result.valid
                    and result.reward == success
                    and not result.unjustified
                    and result.spent == budget - h
                    and value(live, h) == success,
                    "invalid stop or missed continuation",
                )
                if success:
                    check(move.witnesses == (name,), "misidentified candidate")
                wins += result.reward
                spent += result.spent
                break
            check(h > 0 and move in view.available, "invalid policy action")
            col = columns[move]
            score = value(live & col, h - 1) + value(live & ~col, h - 1)
            check(score == value(live, h), "policy sacrifices an attainable success")
            bit = (words[index] >> move) & 1
            live &= col if bit else ~col
            view = trial.measure(move)
            check(view.history[-1] == (move, bit), "wrong returned evidence")
    value.cache_clear()
    check(wins == max(forced), "policy misses the optimum")
    return {"q": forced, "fixed": fixed, "wins": wins, "spent": spent, "states": len(choices)}


def small(k, all_ranks):
    data = list(rows(k))
    n, e = len(data), k + 3
    expected = bounds(k)
    check(expected == start_counts(k) and n == expected["rows"], "wrong population or formula")
    dense = explicit_starts(k)
    check((dense.n, dense.m) == (n, e + 3), "wrong expanded joint shape")
    first, second = dense.columns[-3:-1]
    control = dense.columns[-1]
    check(
        first.bit_count() == second.bit_count() == control.bit_count()
        and len({min(c, dense.full ^ c) for c in dense.columns} - {0}) == dense.m,
        "invalid expanded control",
    )
    by_site = {}
    for i, (x, y) in enumerate(data):
        site = x % (1 << e)
        check(y % (1 << e) == site, "ordinary reading differs")
        check(
            tuple(dense.read(i, j) for j in range(e + 2))
            == tuple((x >> j) & 1 for j in range(e + 1)) + (y >> e,),
            "dense export mismatch",
        )
        check(
            by_site.setdefault(site, dense.read(i, e + 2)) == dense.read(i, e + 2),
            "control refines an old class",
        )
    devices = {}
    for arm in ARMS:
        device = Implicit(k, arm)
        physical = {x: {"left": x, "right": y, "base": x % (1 << e)}[arm] for x, y in data}
        check(
            device.n == n and device.m == e + int(arm != "base") and len(physical) == n,
            "wrong public size",
        )
        for name in range(1 << (e + 1)):
            check(device.contains(name) == (name in physical), "membership")
            if name in physical:
                check(physical[name] == device.word(name), "wrong complete response")
            else:
                rejects(device.word, name)
        outcome = assignment_sweep(device, physical, all_ranks)
        if arm != "base":
            outcome["policy"] = policy(device, physical)
        devices[arm] = outcome
    qa, qb = (devices[a]["policy"]["q"] for a in ("left", "right"))
    check(
        all(x < max(qa) or y < max(qb) for x, y in zip(qa, qb, strict=True)),
        "an optimal first action is shared",
    )
    return {"rows": n, "arms": devices, "shared": shared(k, data, devices)}


def shared(k, data, devices):
    """Verify each history-only common strategy simultaneously on both hidden arms."""
    from probefork.implicit import shared_start

    goal = bounds(k)
    m, width = goal["budget"], goal["tests"]
    maxima = goal["left"], goal["right"]
    qa, qb = [devices[a]["policy"]["q"] for a in ("left", "right")]
    bound = max(x + y for x, y in zip(qa, qb, strict=True))
    check(bound == sum(maxima) - 1, "shared-opening upper bound")
    results = {}
    for opening in ("left", "right"):
        wins = [0, 0]
        stack = [((), tuple(tuple(w) for w in zip(*data, strict=True)))]
        visited = 0
        while stack:
            path, both = stack.pop()
            visited += 1
            move = shared_start(k, path, opening=opening)
            if not path:
                check(move == (width - 1 if opening == "left" else 3), "wrong common opening")
            a, b = map(len, both)
            check(len(path) == m or a == b, "prefix leaks a conditional count too early")
            if move is None:
                for index, size in enumerate((a, b)):
                    wins[index] += int(size == 1)
                continue
            check(
                0 <= move < width and move not in dict(path) and len(path) < m,
                "unavailable shared action",
            )
            for bit in (0, 1):
                branch = tuple(
                    tuple(w for w in support if ((w >> move) & 1) == bit) for support in both
                )
                if any(branch):
                    stack.append((path + ((move, bit),), branch))
        target = [maxima[0] - (opening == "right"), maxima[1] - (opening == "left")]
        check(wins == target and sum(wins) == bound, "common policy does not attain bound")
        results[opening] = {"wins": wins, "states": visited}
    return results
