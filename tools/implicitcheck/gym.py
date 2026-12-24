"""Trace the count-only Gym interface against independent dense responses."""

from __future__ import annotations

from collections import Counter

import gymnasium as gym
import numpy as np

import probefork.gym  # noqa: F401  registration
from tools.highstarts.construction import rows

from . import ARMS, bounds, check, rejects
from .large import Reference

ENV = "ProbeFork-Counts-v0"


def decode(vector):
    return int("".join(str(int(i)) for i in vector[::-1]), 2)


def draws(n, width, arm, shuffled, seed):
    """Reconstruct the seeded draw from its public sampling convention."""
    random = np.random.default_rng(seed)
    selection = int(random.integers(2))
    chosen = ARMS[selection] if arm == "random" else arm
    support = 2 ** ((n - 1).bit_length())
    while True:
        width_bytes = ((n - 1).bit_length() + 7) // 8
        rank = int.from_bytes(random.bytes(width_bytes), "little") % support
        if rank < n:
            break
    tests = list(range(width))
    flip = [0] * width
    if shuffled:
        tests = random.permutation(width).tolist()
        flip = random.integers(2, size=width).tolist()
    return chosen, rank, tests, flip


def dense(k, library, arm, shuffled, seed, *, optical=False, stop=False):
    width = k + 4 - int(arm == "base")
    budget = width if seed % 2 else k + 1
    run = gym.make(
        ENV,
        order=k,
        arm=arm,
        shuffle=shuffled,
        grating=optical,
        budget=budget,
        render_mode="ansi",
    )
    state, info = run.reset(seed=seed)
    check(not info, "reset disclosed extra information")
    actual, index, tests, flip = draws(len(library), width, arm, shuffled, seed)
    support = [(a if actual != "right" else b) % (1 << width) for a, b in library]
    truth = support[index]
    seen = [-1] * width
    ended = False
    costs = 0
    while True:
        check(
            set(state) == {"counts", "survivors", "remaining", "readings"}
            and run.observation_space.contains(state)
            and list(state["readings"]) == seen
            and decode(state["survivors"]) == len(support)
            and state["remaining"].tolist() == [budget - costs],
            "observation field, count or budget disagrees",
        )
        check(
            run.render() == f"{len(support)} candidates, {budget - costs} readings left.",
            "render disclosed unexpected details",
        )
        for slot, test in enumerate(tests):
            yes = sum(((x >> test) & 1) ^ flip[slot] for x in support)
            want = (len(support) - yes, yes) if seen[slot] < 0 else (0, 0)
            check(tuple(map(decode, state["counts"][slot])) == want, "wrong displayed forecast")
        if ended:
            break
        mask = [v == -1 for v in seen] + [True]
        check(run.unwrapped.action_masks().tolist() == mask, "incorrect action mask")
        move = width if stop else next(i for i in reversed(range(width)) if mask[i])
        if move < width:
            axis = tests[move]
            response = (truth >> axis) & 1
            seen[move] = response ^ flip[move]
            support = [v for v in support if (v >> axis) & 1 == response]
            costs += 1
        # Mutating returned arrays may not alter the referee or the next observation.
        for value in state.values():
            value.fill(0)
        state, reward, ended, cut, info = run.step(np.int64(move))
        pure = len(set(support)) == 1
        check(ended == (pure or costs == budget or stop) and not cut, "wrong termination")
        check(reward == float(pure), "Gym reward differs from terminal evidence")
        label = "unresolved" if not pure else "identified" if len(support) == 1 else "ambiguous"
        expected = {"valid": True, "status": label, "spent": costs, "unjustified": False}
        check(info == (expected if ended else {}), "unexpected agent-visible info")
    rejects(run.step, width, error=RuntimeError)
    run.close()
    return label, costs


def differences():
    """Count forecasts need not agree after the kth reading."""
    pair = [gym.make(ENV, order=3, arm=arm) for arm in ARMS[:2]]
    observed = [env.reset(seed=0)[0] for env in pair]
    for action in (3, 4, 5):
        x, y = observed
        check(all(np.array_equal(x[k], y[k]) for k in x), "arm revealed before order k")
        observed = [env.step(action)[0] for env in pair]
    for env in pair:
        env.close()
    check(
        np.array_equal(observed[0]["readings"], observed[1]["readings"])
        and all(decode(o["survivors"]) == 3 for o in observed),
        "paired histories not aligned",
    )
    counts = [tuple(map(decode, o["counts"][6])) for o in observed]
    check(counts == [(1, 2), (2, 1)], "missing forecast distinction")
    return {"history": [[3, 0], [4, 1], [5, 0]], "next_test": 6, "counts": counts}


def wide():
    """Check count encoding and conditional forecasts above the signed 64-bit limit."""
    k = 65
    env = gym.make(ENV, order=k, arm="right", budget=3)
    reference = Reference(k)
    state, _ = env.reset(seed=47)
    h = ()
    check(decode(state["survivors"]) == bounds(k)["rows"] > (1 << 63), "large counts truncated")
    for i in (0, 1, 2, 3):
        check(decode(state["survivors"]) == reference.count("right", h), "incorrect wide count")
        for j in (3, 6, 11, k + 3):
            expected = tuple(reference.count("right", h + ((j, b),)) for b in (0, 1))
            check(tuple(map(decode, state["counts"][j])) == expected, "wide forecast")
        if i < 3:
            state, _, end, _, _ = env.step(i)
            check(end == (i == 2), "wide episode budget")
            h += ((i, int(state["readings"][i])),)
    reference.clear()
    env.close()
    return bounds(k)["rows"]


def inspect():
    outcomes = Counter()
    spent = 0
    for k in (3, 4, 6):
        cases = list(rows(k))
        for arm in (*ARMS, "random"):
            for shuffled in (False, True):
                for seed in (0, 9, 14, 23):
                    label, cost = dense(
                        k,
                        cases,
                        arm,
                        shuffled,
                        seed,
                        optical=(seed == 9),
                        stop=(seed == 14),
                    )
                    outcomes[label] += 1
                    spent += cost
    env = gym.make(ENV)
    for move in (False, -1, None, [0], 0.0, np.uint64(2**63), {}, 8):
        env.reset(seed=1)
        _, reward, finished, cut, info = env.step(move)
        check(
            reward == -1 and finished and not cut and info == {"valid": False, "status": "illegal"},
            "unexpected illegal-action result",
        )
    env.reset(seed=35)
    env.step(1)
    check(env.step(1)[1] == -1, "repeated purchase")
    env.close()
    return {
        "episodes": dict(outcomes),
        "purchases": spent,
        "paired_observations": differences(),
        "order_65_rows": wide(),
    }
