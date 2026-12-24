"""Check off-policy states, the value of each forced next test and actual episodes."""

from __future__ import annotations

from collections import Counter
from random import Random

from probefork import ImplicitEpisode, ImplicitObservation, Mixture, MixturePlanner

from . import ARMS, RULES, check, survivor, table
from .planner import stored
from .policy import Direct, display


def conditional(planner, oracle, history, local, relabel, h):
    model = planner.instrument
    live = survivor(oracle.columns, oracle.full.bit_count(), local)
    used = sum(1 << j for j, _ in local)
    check(live and model.count(history) == live.bit_count(), "conditional population")
    best = display(oracle.best(live, h))
    expected = {relabel[j]: display(v) for j, v in oracle.q(live, h, used).items()}
    check(stored(planner.value(h, history)) == best, "conditional cost", h, history)
    check(planner.maximum(h, history) == best[0], "conditional maximum")
    actual = {j: stored(v) for j, v in planner.q(h, history).items()}
    check(actual == expected, "forced values", history, h)
    obs = ImplicitObservation(model, history, h)
    for action, exact in ((planner.act(obs), True), (planner.prefix_action(obs), False)):
        if type(action) is int:
            check(expected[action][0] == best[0], "lost successes")
            if exact:
                check(
                    best[1] > 0 and action == min(j for j, v in expected.items() if v == best),
                    "optimal decision or tie order",
                )
        else:
            check(model.verify(history, action, budget=len(history)), "conditional certificate")
            check(
                best[1] == 0
                and best[0] == (live.bit_count() if action.verdict != "unresolved" else 0),
                "early stop or wrong score",
            )
    return len(expected)


def play(model, names, expected, planner, *, prefix):
    solved = spent = 0
    move = planner.prefix_action if prefix else planner.act
    for name in names:
        episode = ImplicitEpisode(model, name)
        obs = episode.observe()
        while type(action := move(obs)) is int:
            obs = episode.measure(action)
        verdict = episode.submit(action)
        check(verdict.valid and verdict.spent == len(obs.history), "terminal verdict")
        solved += verdict.reward
        spent += verdict.spent
    check(solved == expected[0] and spent >= expected[1], "episode totals")
    if not prefix:
        check(spent == expected[1], "unnecessary measurements")
    return spent


def small():
    counts = Counter()
    for rule in RULES:
        for t, b in ((1, 0), (2, 1), (3, 3)):
            data = table(t, b, rule)
            for arm in ARMS:
                model = Mixture(t + 2, arm, b, rule == "union")
                planner = MixturePlanner(model)
                oracle = Direct(data[arm], model.m)
                names = data["left"]
                check(tuple(model.unrank(i) for i in range(model.n)) == names, "full rank list")
                check(tuple(model.word(name) for name in names) == data[arm], "response words")
                check(
                    {name for name in range(1 << (model.e + 1)) if model.contains(name)}
                    == set(names),
                    "membership",
                )
                histories = {()}
                for i in range(4):
                    tests = list(range(model.m))
                    Random(600 + i).shuffle(tests)
                    w = data[arm][i * len(names) // 4]
                    transcript = tuple((j, w >> j & 1) for j in tests)
                    histories.update(transcript[:depth] for depth in range(1, model.m + 1))
                for hist in sorted(histories):
                    budgets = (0, 1, 3, model.m + 1) if hist else range(model.m + 2)
                    for h in budgets:
                        counts["forced"] += conditional(
                            planner, oracle, hist, hist, range(model.m), h
                        )
                        counts["states"] += 1
                if t <= 2:
                    expected = display(oracle.best(oracle.full, t + 3))
                    for prefix in (False, True):
                        cost = play(model, names, expected, planner, prefix=prefix)
                        counts["extra_prefix_purchases"] += cost - expected[1]
                        counts["episodes"] += len(names)
                oracle.best.cache_clear()
    return dict(counts)


def residual():
    """The six local tables realized inside the large device after 29 tag readings."""
    counts = Counter()
    tags = list(range(5, 37))
    Random(781).shuffle(tags)
    for rule in RULES:
        for arm in ARMS:
            model = Mixture(34, arm, 16, rule == "union")
            planner = MixturePlanner(model)
            mapping = (*range(5), *tags[29:], 37)
            for b in range(-1, 5):
                q = 16 - b
                prefix = tuple((j, int(i < q)) for i, j in enumerate(tags[:29]))
                words = table(3, b, rule)[arm]
                oracle = Direct(words, 9 - int(arm == "base"))
                w = words[len(words) // 2]
                for subset in ((), (5,), (6, 4), ((1, 7) if arm == "base" else (8, 3))):
                    local = tuple((j, w >> j & 1) for j in subset)
                    # An early masked measurement tests parity conditioning as well.
                    hist = (
                        tuple((mapping[j], x ^ ((q & 1) if j == 8 else 0)) for j, x in local)
                        + prefix
                    )
                    for h in sorted({1, 3, 6 - len(local)}):
                        counts["forced"] += conditional(planner, oracle, hist, local, mapping, h)
                        counts["states"] += 1
                oracle.best.cache_clear()
                counts["contexts"] += 1
    return dict(counts)
