"""Reject forged evidence, invalid ranks, duplicate purchases and unearned rewards."""

from __future__ import annotations

from dataclasses import replace

from probefork.implicit import (
    Implicit,
    ImplicitEpisode,
    ImplicitObservation,
    ImplicitReport,
    explicit_starts,
    optimal_start_policy,
    shared_start,
    start_counts,
)

from . import ARMS, check, history, rejects


def tampering(device, h):
    report = device.prove(h)
    budget = len(h)
    check(device.verify(h, report, budget=budget), "invalid baseline certificate")
    names = report.witnesses
    corruptions = [
        *({field: value} for field in ("mask", "bits", "size") for value in (False, -1, 0.5)),
        {"mask": report.mask | 1 << device.m},
        {"bits": report.bits ^ 1},
        {"size": report.size + 1},
        {"verdict": "solved"},
        {"witnesses": ()},
        {"witnesses": (names[0], names[0])},
        {"witnesses": (0,)},
        {"witnesses": (-1,)},
        {"witnesses": (True,)},
        {"witnesses": list(names)},
        {"witnesses": (1 << (device.m + 1),)},
        {"separator": False},
        {"separator": device.m},
    ]
    if report.verdict == "unresolved":
        corruptions.extend(
            [
                {"separator": None},
                {"witnesses": names[:1]},
                {"verdict": "identified", "witnesses": names[:1], "separator": None, "size": 1},
                {"verdict": "ambiguous", "separator": None},
            ]
        )
        if h:
            corruptions.append({"separator": h[0][0]})
    else:
        corruptions.extend(
            [
                {"verdict": "unresolved", "separator": 0},
                {"verdict": "ambiguous" if len(names) == 1 else "identified"},
            ]
        )
        if len(names) == 2:
            corruptions.append({"witnesses": names[:1]})
    for change in corruptions:
        check(
            not device.verify(h, replace(report, **change), budget=budget),
            f"accepted report mutation {change!r}",
        )
    check(not device.verify(h, report, budget=budget - 1), "accepted unaffordable proof")
    check(not device.verify(h, report, budget=True), "boolean budget")
    check(not device.verify(h, None, budget=budget), "missing report")
    return len(corruptions)


def negative(k):
    for order in (2, True, 3.0, None):
        rejects(Implicit, order)
        rejects(start_counts, order)
    rejects(Implicit, k, "missing")
    rejects(explicit_starts, 9)
    rejects(shared_start, k, opening="base")
    rejects(optimal_start_policy, ImplicitObservation(Implicit(k, "base"), (), k + 1))
    # The same fully specified response word exists in both upgrades. At this
    # changed doubleton its unique named witness is different on each arm.
    a, b = Implicit(k, "left"), Implicit(k, "right")
    final = history((1 << a.m) - 1, 3)
    left, right = a.prove(final), b.prove(final)
    check(
        left.witnesses == (3,)
        and right.witnesses == (3 + (1 << a.e),)
        and not a.verify(final, right, budget=a.m)
        and not b.verify(final, left, budget=b.m),
        "accepted a valid name from the wrong instrument",
    )
    base = Implicit(k, "base")
    ordinary = history((1 << base.m) - 1, 3)
    twin = base.prove(ordinary)
    reversed_names = replace(twin, witnesses=twin.witnesses[::-1])
    check(
        base.verify(reversed(ordinary), reversed_names, budget=base.m)
        and not base.verify(
            ordinary, replace(twin, verdict="unresolved", separator=0), budget=base.m
        ),
        "ambiguous class mistaken for a separable pair",
    )
    # Any separating witnesses suffice. The verifier should not require
    # its own particular choice of witness tuple or test.
    alternate = ImplicitReport("unresolved", 0, 0, a.n, (3, 3 + (1 << a.e)), a.e)
    check(a.verify((), alternate, budget=0), "rejected a valid alternative separator")
    count = 0
    for arm in ARMS:
        d = Implicit(k, arm)
        for name in (False, 1.0, -1, 0, None, 1 << (d.e + 1)):
            check(not d.contains(name), "bad mechanism name")
            for fn in (d.word, d.specimen):
                rejects(fn, name)
            rejects(ImplicitEpisode, d, name)
        for index in (-1, 0.0, None, True, d.n):
            rejects(d.unrank, index)
        for budget in (-1, 1.0, True):
            rejects(ImplicitEpisode, d, 2, budget)
        rejects(ImplicitEpisode, d, 2, grating=1)
        for bad in (
            ((0, 1), (0, 0)),
            ((0, 1), (0, 1)),
            ((d.m, 0),),
            ((0, True),),
            ((0, 2),),
            ((True, 0),),
            (("0", 0),),
            ((1,),),
            ((None, 0),),
            ({0: 1, 1: 0},),
            {"j": 0},
            None,
        ):
            for fn in (d.count, d.prove, d.branches):
                rejects(fn, bad)
            rejects(d.unrank, 0, bad)
            rejects(d.sample, 17, bad)
            check(not d.verify(bad, d.prove(), budget=d.m), "accepted malformed history")
        invalid = history((1 << d.e) - 1, 1)
        check(not d.count(invalid), "nonexistent site accepted")
        rejects(d.sample, 42, invalid)
        rejects(d.prove, invalid)
        rejects(d.branches, invalid)
        check(not d.verify(invalid, d.prove(), budget=d.m), "empty report accepted")
        count += tampering(d, ())
        count += tampering(d, ((0, 0),))
        count += tampering(d, history((1 << d.m) - 1, d.word(2)))
        count += tampering(d, history((1 << d.m) - 1, d.word(7)))
        forged = ImplicitReport("identified", 0, 0, 1, (2,))
        game = ImplicitEpisode(d, 2, budget=0)
        check(game.observe().available == (), "free test with zero budget")
        rejects(game.measure, 0)
        result = game.submit(forged)
        check(
            not result.valid and result.reward == -1 and result.unjustified and result.spent == 0,
            "unearned identification",
        )
        rejects(game.submit, forged, error=RuntimeError)
        rejects(game.measure, 0, error=RuntimeError)
        game = ImplicitEpisode(d, 2, budget=2)
        check(game.observe() == ImplicitEpisode(d, 3, 2).observe(), "candidate disclosed at reset")
        view = game.measure(1)
        for action in (1, -1, True, d.m):
            rejects(game.measure, action)
            check(game.observe() == view, "rejected purchase changed state")
        check(game.measure(0).remaining == 0, "budget accounting")
        rejects(game.measure, 2)
        result = game.submit(d.prove(game.observe().history))
        check(result.valid and result.spent == 2 and result.reward == 0, "valid uncertainty")
        if arm != "base":
            rejects(optimal_start_policy, ImplicitObservation(d, (), k))
            off = ((0, 0),)
            rejects(optimal_start_policy, ImplicitObservation(d, off, k))
            rejects(shared_start, k, off, opening=arm)
            rejects(shared_start, k, ((0, 0), (0, 0)), opening=arm)
            rejects(shared_start, k, history((1 << (k + 2)) - 1, 0), opening=arm)
    return {
        "mutated_reports_rejected": count,
        "opposite_instrument_witnesses_rejected": 2,
        "alternative_separator_accepted": True,
    }
