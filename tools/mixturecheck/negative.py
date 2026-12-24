"""Adverse evidence at the switching boundary and at both ends of the tag cube."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from probefork import ImplicitEpisode, Mixture, MixturePlanner

from . import ARMS, RULES, check, rejects


def readings(word, width):
    return tuple((j, word >> j & 1) for j in range(width))


def bad_reports(model, hist):
    r = model.prove(hist)
    check(model.verify(hist, r, budget=len(hist)), "baseline report rejected")
    names = r.witnesses
    mutations = [
        {"mask": r.mask ^ 1},
        {"bits": r.bits ^ 2},
        {"size": r.size + 1},
        {"size": float(r.size)},
        {"verdict": "identity"},
        {"witnesses": ()},
        {"witnesses": list(names)},
        {"witnesses": (names[0], names[0])},
        {"witnesses": (True,)},
        {"separator": True},
        {"separator": model.m},
    ]
    if r.verdict == "unresolved":
        mutations += [
            {"verdict": "identified", "size": 1, "witnesses": names[:1], "separator": None},
            {"verdict": "ambiguous", "separator": None},
            {"separator": None},
            {"witnesses": names[:1]},
        ]
    else:
        mutations += [
            {"verdict": "unresolved", "separator": 0},
            {"verdict": "ambiguous" if r.size == 1 else "identified"},
        ]
    for edit in mutations:
        check(not model.verify(hist, replace(r, **edit), budget=len(hist)), "forged report", edit)
    check(not model.verify(hist, r, budget=len(hist) - 1), "over-budget report")
    check(not model.verify(hist, r, budget=True), "Boolean budget")
    return len(mutations) + 2


def run():
    summary = Counter()
    for rule in RULES:
        a, b, base = [Mixture(34, arm, 16, rule == "union") for arm in ARMS]
        # The left name at site 0 is a fixed singleton below the threshold,
        # a fixed doubleton at equality, and a changed doubleton above it.
        for weight in (15, 16, 17):
            site = ((1 << weight) - 1) << 5
            ordinary = readings(site, a.e)
            size = 1 if weight == 15 else 2
            check(a.count(ordinary) == b.count(ordinary) == base.count(ordinary) == size, "switch")
            for device in (a, b, base):
                report = device.prove(ordinary)
                expected = (
                    "identified" if size == 1 else ("ambiguous" if device == base else "unresolved")
                )
                check(report.verdict == expected, "wrong switching status")
                summary["invalid_claims"] += bad_reports(device, ordinary)
            if size == 2:
                full = ordinary + ((a.e, 0),)
                left, right = a.prove(full), b.prove(full)
                check(a.verify(full, right, budget=a.m) == (weight == 16), "cross-arm substitution")
                check(b.verify(full, left, budget=b.m) == (weight == 16), "cross-arm substitution")
                tie = base.prove(ordinary)
                check(
                    base.verify(
                        ordinary, replace(tie, witnesses=tie.witnesses[::-1]), budget=base.m
                    ),
                    "unordered tie",
                )
                for higher in (a, b):
                    check(not higher.verify(ordinary, tie, budget=base.m), "base proof reused")
                if weight == 17:
                    game = ImplicitEpisode(a, left.witnesses[0], a.m)
                    for j in range(a.m):
                        game.measure(j)
                    result = game.submit(right)
                    check(
                        not result.valid and result.reward == -1 and result.unjustified,
                        "false positive reward",
                    )
                    rejects(game.submit, left, error=RuntimeError)
                    rejects(game.measure, 0, error=RuntimeError)
            summary["weight_transitions"] += 1
        for model in (a, b, base):
            planner = MixturePlanner(model)
            invalid = (
                ((1, 0), (1, 1)),
                ((0, 0), (0, 0)),
                ((1, True),),
                ((False, 1),),
                ((model.m, 1),),
                ((-1, 0),),
                ((0, 2),),
                {0: 0},
                (b"\x01\x00",),
            )
            for hist in invalid:
                for fn in (model.count, model.branches, model.prove):
                    rejects(fn, hist)
                check(not model.verify(hist, model.prove(), budget=model.m), "bad observations")
                for fn in (planner.maximum, planner.value, planner.q):
                    rejects(fn, 0, hist)
                summary["malformed_histories"] += 1
            for fn in (planner.maximum, planner.value, planner.q):
                rejects(fn, 0, readings(1, 5))
                rejects(fn, True)
            for name in (1, -1, False, 1 << (model.e + 1)):
                check(not model.contains(name), "invalid name")
                rejects(model.word, name)
                rejects(ImplicitEpisode, model, name)
            for index in (model.n, -1, False, 2.0):
                rejects(model.unrank, index)
            episode = ImplicitEpisode(model, model.unrank(3), 2)
            baseline = episode.observe()
            object.__setattr__(baseline.instrument, "threshold", 0)
            check(episode.observe().instrument == model, "mutable observation")
            episode.measure(0)
            rejects(episode.measure, 0)
            episode.measure(1)
            rejects(episode.measure, 2)
    return dict(summary)
