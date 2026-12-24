"""One-error certification across the actual interactive and Gymnasium interfaces."""

from dataclasses import replace
from fractions import Fraction

import pytest

from probefork import (
    ErrorOracle,
    FaultEpisode,
    FaultPlanner,
    Oracle,
    Report,
    Table,
    indices,
    prove_one,
    verify_one,
)
from probefork.realize import realize
from probefork.tolerance import coverage, finite_pair, laboratory, tolerant_pair
from tools.check_tolerance import check


def test_robust_reports_allow_previous_separator_but_reject_forgery():
    t = Table(3, (2, 0))
    h = ((0, 0), (1, 0))
    valid = prove_one(t, h)
    assert valid == Report("unresolved", (0, 1, 2), 0)
    assert verify_one(t, h, valid, budget=2)
    for r in (
        Report("identified", (0,)),
        Report("ambiguous", (0, 2)),
        replace(valid, separator=False),
        replace(valid, separator=1),
        replace(valid, candidates=(False, 1, 2)),
        replace(valid, candidates=(0, 1, 1)),
        replace(valid, candidates=(0, 1)),
        replace(valid, verdict="ambiguous"),
        replace(valid, candidates=()),
        None,
    ):
        assert not verify_one(t, h, r, budget=2)
    for corrupt in (h + h, ((0, True),), ((True, 0),), ((1, -1),), ((),), None):
        assert not verify_one(t, corrupt, valid, budget=5)
    assert not verify_one(t, h, valid, budget=1)
    a = prove_one(t, ((0, 0), (1, 1)))
    assert a == Report("ambiguous", (0, 2))
    assert verify_one(t, ((0, 0), (1, 1)), a, budget=2)
    assert not verify_one(Table(2, (0, 0)), ((0, 1), (1, 1)), Report("ambiguous", ()), budget=2)
    with pytest.raises(ValueError):
        prove_one(Table(2, (0, 0)), ((0, 1), (1, 1)))


def test_every_fault_position_on_the_small_optical_apparatus():
    fam = realize(laboratory(3), "aperture")
    a, b = tolerant_pair(3)
    assert a == fam.left.compile() and b == fam.right.compile()
    assert Oracle(a).value(4).solved == Oracle(b).value(4).solved
    for panel, t, expected in ((fam.left, a, Fraction(23, 300)), (fam.right, b, Fraction(0))):
        agent = FaultPlanner(t)
        total = solved = spent = 0
        for row in range(t.n):
            for flip in (None, *range(t.m)):
                weight = 1 if flip is not None else 9 * t.m
                total += weight
                ep = FaultEpisode(panel, row, 4, flip=flip)
                assert ep.observe().history == ()
                while True:
                    obs = ep.observe()
                    assert row in indices(obs.live)
                    action = agent(obs)
                    if type(action) is Report:
                        assert row in action.candidates
                        out = ep.submit(action)
                        assert out.valid and not out.unjustified
                        assert out.reward == int(action.verdict == "identified")
                        solved += weight * out.reward
                        spent += weight * out.spent
                        with pytest.raises(RuntimeError):
                            ep.measure(0)
                        with pytest.raises(RuntimeError):
                            ep.submit(action)
                        break
                    assert action in obs.available
                    got = ep.measure(action)
                    assert got.history[-1] == (action, t.read(row, action) ^ int(flip == action))
        v = agent.solver.solve(4)[0]
        assert Fraction(solved, total) == expected
        assert (solved, spent) == (v.solved, -v.neg_cost)


def test_bogus_correct_guess_and_repeat_query():
    p = realize(laboratory(), "circuit").left
    ep = FaultEpisode(p, 3, 4, flip=0)
    assert ep.measure(0).live == ep.observe().table.full
    with pytest.raises(ValueError):
        ep.measure(0)
    bad = ep.submit(Report("identified", (3,)))
    assert not bad.valid and bad.unjustified and bad.reward == -1
    with pytest.raises(ValueError):
        FaultEpisode(p, 0, 4, flip=False)


def test_width_family():
    cases = [check(k) for k in (3, 4, 5)]
    assert [r["clean"] for r in cases] == [1, 3, 6]
    assert coverage(3).rate == Fraction(1, 12)
    assert coverage(3).weighted(Fraction(1)) == Fraction(1, 60)
    for power in (4, 8, 11, 15):
        q = 1 << power
        info = coverage(q - 1)
        assert 0 < info.rate <= Fraction(q - 1, q + 3)
        assert info.weighted(0) == info.rate
    with pytest.raises(ValueError):
        coverage(2)
    with pytest.raises(ValueError):
        tolerant_pair(13)
    with pytest.raises(ValueError):
        coverage(3).weighted(2)


@pytest.mark.parametrize("track", ("verdict", "select", "submit"))
def test_error_track_real_rollouts(track):
    gym = pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    import numpy as np
    import probefork.gym  # noqa: F401

    p = realize(laboratory(), "aperture").left
    env = gym.make("ProbeFork-OneError-v0", track=track, n=12, m=4, budget=4, pool=(p,))
    check_env(env.unwrapped, skip_render_check=True)
    t = p.compile()
    solver = ErrorOracle(t)
    for seed in range(12):
        obs, info = env.reset(seed=seed)
        assert info == {} and np.all(obs["readings"] == -1)
        hist = ()
        while True:
            _, j = solver.solve(int(obs["remaining"][0]), hist)
            if j is None and track == "select":
                j = int(np.flatnonzero(env.unwrapped.action_masks())[0])
            r = prove_one(t, hist)
            op = (
                j
                if j is not None
                else t.m + ("identified", "ambiguous", "unresolved").index(r.verdict)
            )
            act = op
            if track == "submit":
                act = np.array(
                    [
                        op,
                        *[int(i in r.candidates) for i in range(t.n)],
                        t.m if r.separator is None else r.separator,
                    ]
                )
            assert env.unwrapped.action_masks()[op]
            obs, reward, done, trunc, info = env.step(act)
            if j is not None:
                hist += ((j, int(obs["readings"][j])),)
            assert not trunc and env.observation_space.contains(obs)
            if done:
                assert info["valid"] and info["spent"] == len(hist)
                assert reward == int(prove_one(t, hist).verdict == "identified")
                break
    env.close()


@pytest.mark.parametrize(
    "k,blocked,n,left,right", [(3, False, 12, 2, 0), (4, False, 22, 5, 1), (4, True, 24, 4, 0)]
)
def test_finite_extremizers(k, blocked, n, left, right):
    from tools.check_convex import profiles

    fam = realize(laboratory(k, finite=True, blocked=blocked), "aperture")
    pair = finite_pair(k, blocked=blocked)
    assert (fam.left.compile(), fam.right.compile()) == pair
    profiles(*pair, k)
    for t, target in zip(pair, (left, right), strict=True):
        assert t.n == n
        for clean in (1, 9 * t.m):
            score = ErrorOracle(t, clean).solve(k + 1)[0]
            assert score.solved == (clean + 1) * target
