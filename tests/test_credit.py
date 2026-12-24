"""A terminal training signal cannot turn an invalid report into a certificate."""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import pytest

from probefork import Panel, Table, Report, prove, training_credit, priority_reward
from experiments.incentives.threshold import arbitrary, compact, frontier, shielded, threshold


def test_four_cases():
    t = Table(3, (4,))
    for h, report, expected in (
        ((), prove(t, ()), (False, 0, -6)),
        ((), Report("ambiguous", (0, 1, 2)), (False, -1, -7)),
        (((0, 0),), Report("identified", (0,)), (True, -1, -1)),
        (((0, 0),), Report("ambiguous", (0, 1)), (True, 1, 1)),
        (((0, 1),), Report("identified", (2,)), (True, 1, 1)),
    ):
        r = training_credit(t, h, report, budget=1)
        assert (r.conclusive, r.reward, r.utility) == expected
    for bad in ([(1, 1)], [(0, 2)], [(0, 1), (0, 1)], [(False, 0)], None, [()]):
        with pytest.raises(ValueError):
            training_credit(t, bad, None, budget=1)


@pytest.mark.parametrize(
    "values",
    [
        (0, True, 1),
        (True, False, 0),
        (3, False, 1),
        (3, True, 0),
        (3, True, 2),
        (3, False, False),
        (3, 1, 1),
    ],
)
def test_bad_scores(values):
    with pytest.raises(ValueError):
        priority_reward(*values)


def test_strict_weight_all_possible_counts():
    # An unresolved leaf contains at least two different cases.
    for n in range(2, 24):
        for low, high in product(range(n + 1), repeat=2):
            if low >= high or n - 1 in (low, high):
                continue
            required = Fraction(low + n, high - low)
            assert required <= 2 * n - 3 < 2 * n
        t, b, j = arbitrary(n)
        prices = frontier(t, b, honest=j, tie_only=False)
        assert threshold(prices) == 2 * n - 3
        assert max(prices, key=lambda c: prices[c] + 2 * n * c) == max(prices)


@pytest.mark.parametrize("b", [2, 3, 4, 5, 6])
def test_budget_limit_with_reporting_errors(b):
    build = compact if b >= 5 else shielded
    t = build(b)
    f = frontier(t, b)
    m = 1 << b
    assert max(f) == m and f[m] == -m and f[m - 1] == m - 1
    assert threshold(f) == 2 * m - 1
    if b >= 5:
        assert threshold(f) == t.n


def test_priority_env():
    gym = pytest.importorskip("gymnasium")
    from probefork.gym import EvidencePriority

    with pytest.raises(ValueError):
        EvidencePriority(gym.make("ProbeFork-OneError-v0"))
    env = EvidencePriority(gym.make("ProbeFork-v0", n=16, budget=3))
    env.reset(seed=17)
    m = env.unwrapped.m
    _, r, done, _, info = env.step(m + 2)
    assert done and info["verified_reward"] == 0 and not info["conclusive"]
    assert r == -32 and info["valid"]
    env.reset(seed=17)
    _, r, done, _, info = env.step(m)
    assert done and info["verified_reward"] == -1 and info["unjustified"] and r == -33
    env.reset(seed=17)
    assert env.step(0)[1:] == (0.0, False, False, {})
    _, r, done, _, info = env.step(0)
    assert done and info["status"] == "illegal" and info["verified_reward"] == -1 and r == -33
    env.close()


def test_transfer_schedules():
    pytest.importorskip("gymnasium")
    from probefork.gym import ProbeEnv, EvidencePriority

    data = Path(__file__).resolve().parents[1] / "examples" / "optics" / "information-plus.json"
    panel = Panel.from_dict(json.loads(data.read_bytes()))
    env = EvidencePriority(ProbeEnv(pool=[panel], n=16, m=4, budget=5, track="verdict"))
    env.reset(seed=3)
    for j in range(5):
        assert not env.step(j)[2]
    _, r, done, _, info = env.step(5)
    assert done and r == info["verified_reward"] == 1 and info["conclusive"]
    env.reset(seed=3)
    for j in range(5):
        env.step(j)
    _, r, done, _, info = env.step(6)
    assert done and r == info["verified_reward"] == -1 and info["conclusive"]
    env.close()


def test_multiplier_roles():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.incentives.train import credit

    r = torch.tensor([1, -1, -1, 0])
    a = torch.tensor([1, 0, 1, 0])
    vals = {k: credit(k, r, a, 16) for k in ("signed", "priority", "peer", "paired", "evidence")}
    assert all(torch.equal(y, r + 1) for x, y in vals.values())
    assert torch.equal(vals["signed"][0], r + 1)
    assert torch.equal(vals["evidence"][0], a)
    assert torch.equal(vals["priority"][0] - vals["peer"][0], torch.tensor([1, -1, 1, -1]))
    assert torch.equal(vals["priority"][0] - vals["paired"][0], 1 - a)


@pytest.mark.parametrize("effect", ["invert", "early", "edit", "illegal"])
def test_priority_rejects_changed_grades(effect):
    gym = pytest.importorskip("gymnasium")
    from probefork.gym import EvidencePriority, ProbeEnv

    path = Path(__file__).resolve().parents[1] / "examples/optics/information-plus.json"
    panel = Panel.from_dict(json.loads(path.read_bytes()))
    source = ProbeEnv(pool=[panel], n=16, m=4, budget=5, track="verdict")

    class Edit(gym.Wrapper):
        def step(self, action):
            obs, r, done, truncated, info = self.env.step(action)
            if done:
                info["valid"] = True
            return obs, r, done, truncated, info

    wrapped = (
        Edit(source)
        if effect == "edit"
        else gym.wrappers.TransformReward(source, lambda r: 1.0 if effect == "early" else -r)
    )
    env = EvidencePriority(wrapped)
    try:
        env.reset(seed=3)
        if effect != "early":
            for j in range(5):
                assert not env.step(j)[2]
        with pytest.raises(ValueError, match="place EvidencePriority"):
            env.step({"early": 0, "illegal": 1}.get(effect, 6))
    finally:
        env.close()
