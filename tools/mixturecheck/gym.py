"""Optional inspection of the returned Gymnasium arrays and metadata."""

from __future__ import annotations

from collections import Counter

import gymnasium as gym
import numpy as np

import probefork.gym  # noqa: F401  Registers the public environment.
from probefork import Mixture
from tools.implicitcheck.gym import decode, draws

from . import ARMS, RULES, check, rejects, total
from .ranks import Cylinder

ENV = "ProbeFork-Counts-v0"


def episode(t, b, rule, arm, seed, shuffle, grating, extra):
    m = t + 6 - int(arm == "base")
    n = total(t, b, rule)
    budget = m if extra else t + 3
    actual, rank, order, polarity = draws(n, m, arm, shuffle, seed)
    reference = Cylinder(t, b, rule, actual)
    candidate = Mixture(t + 2, actual, b, rule == "union").unrank(rank)
    position, word = reference.rank_word(candidate)
    check(position == rank, "seeded observations")
    env = gym.make(
        ENV,
        family="mixture",
        order=t + 2,
        threshold=b,
        compact=rule == "union",
        arm=arm,
        budget=budget,
        shuffle=shuffle,
        grating=grating,
        render_mode="ansi",
    )
    state, info = env.reset(seed=seed)
    check(not info, "extra reset information")
    history = []
    observed = [-1] * m
    done = False
    while True:
        size, branches = reference.branches(history)
        check(
            set(state) == {"counts", "survivors", "remaining", "readings"}
            and env.observation_space.contains(state),
            "observation contract",
        )
        check(
            state["remaining"].tolist() == [budget - len(history)]
            and state["readings"].tolist() == observed
            and decode(state["survivors"]) == size,
            "state content",
        )
        check(
            env.render() == f"{size} candidates, {budget - len(history)} readings left.",
            "render discloses extra data",
        )
        for slot, j in enumerate(order):
            counts = branches.get(j, (0, 0))
            if polarity[slot]:
                counts = counts[::-1]
            check(tuple(map(decode, state["counts"][slot])) == counts, "displayed counts")
        if done:
            break
        legal = [x < 0 for x in observed] + [True]
        check(env.unwrapped.action_masks().tolist() == legal, "action mask")
        action = next(i for i in reversed(range(m)) if legal[i])
        # Mutating a returned array cannot alter any later observation.
        for data in state.values():
            data.fill(0)
        j = order[action]
        x = (word >> j) & 1
        observed[action] = x ^ polarity[action]
        history.append((j, x))
        state, reward, done, cut, info = env.step(np.int64(action))
        size, branches = reference.branches(history)
        terminal = not any(min(pair) for pair in branches.values())
        check(not cut and done == (terminal or len(history) == budget), "termination")
        verdict = "unresolved" if not terminal else "identified" if size == 1 else "ambiguous"
        expected = {"valid": True, "spent": len(history), "unjustified": False, "status": verdict}
        check(
            reward == float(terminal) and info == (expected if done else {}), "reward or disclosure"
        )
    rejects(env.step, m, error=RuntimeError)
    env.close()
    return verdict, len(history)


def split(rule):
    envs = [
        gym.make(ENV, order=5, threshold=3, family="mixture", arm=arm, compact=rule == "union")
        for arm in ARMS[:2]
    ]
    states = [env.reset(seed=7)[0] for env in envs]
    for action in range(3, 8):
        check(
            all(np.array_equal(states[0][k], states[1][k]) for k in states[0]),
            "pre-final discrepancy",
        )
        transitions = [env.step(action) for env in envs]
        check(all(not term and not info for _, _, term, _, info in transitions), "premature stop")
        states = [r[0] for r in transitions]
    check(
        all(np.array_equal(states[0][k], states[1][k]) for k in states[0] if k != "counts"),
        "unexpected disclosure",
    )
    differing = [
        j for j in range(9) if not np.array_equal(states[0]["counts"][j], states[1]["counts"][j])
    ]
    check(differing == [8], "optional forecast")
    for env in envs:
        _, reward, done, _, info = env.step(9)
        check(done and reward == 0 and info["status"] == "unresolved", "premature submission")
        env.close()
    return {
        "readings": states[0]["readings"].tolist()[3:8],
        "forecast": [list(map(decode, s["counts"][8])) for s in states],
    }


def run():
    summary = Counter()
    for rule in RULES:
        for arm in (*ARMS, "random"):
            for seed in (2, 11, 29):
                outcome, n = episode(3, 1, rule, arm, seed, seed != 2, seed == 11, seed == 29)
                summary[outcome] += 1
                summary["measurements"] += n
        for seed in (13, 29):
            outcome, n = episode(66, 31, rule, "random", seed, True, False, False)
            summary[outcome] += 1
            summary["measurements"] += n
    env = gym.make(ENV, family="mixture", order=4)
    env.reset(seed=61)
    env.step(0)
    _, v, done, _, info = env.step(0)
    check(done and v == -1 and info == {"valid": False, "status": "illegal"}, "repeated action")
    env.close()
    return {"outcomes": dict(summary), "contrasts": {rule: split(rule) for rule in RULES}}
