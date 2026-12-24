"""Exhaustive one-tree sets, matched observations and product rewards."""

from itertools import permutations, product
from random import Random

import pytest

from probefork import (
    Episode,
    JointOracle,
    Oracle,
    Report,
    SuccessSets,
    Table,
    generate,
)
from tools.check_correspondence import evidence
from tools.check_rows import winning_sets


def test_fixed_design_equivalence_and_pair_data():
    observed = evidence()
    assert observed["blind_sum"] == 11
    assert observed["bayes"][:3] == ["11/16", "23/32", "47/64"]


def test_maximal_pruning_and_both_priorities():
    rng = Random(9273)
    for n in range(2, 10):
        for b in range(4):
            a, c = [Table(n, tuple(rng.randrange(1 << n) for _ in range(5))) for _ in range(2)]
            sa, sc = [winning_sets(t, b) for t in (a, c)]
            planner = JointOracle(a, c)
            frontier = {s for s in sa if not any(x != s and x & s == s for x in sa)}
            assert set(planner.left.frontier(b)) == frontier
            points = [
                ((x & y).bit_count(), x.bit_count() + y.bit_count()) for x, y in product(sa, sc)
            ]
            for pref in ("both", "total"):
                score = planner.value(b, first=pref)
                assert (score.both, score.total) == max(
                    points, key=lambda z: z if pref == "both" else z[::-1]
                )
                assert len(score.common) == score.both
            assert planner.value(b, first="total").total == sum(
                Oracle(t).value(b).solved for t in [a, c]
            )


@pytest.mark.parametrize("domain", ["circuit", "optics", "airfoil", "iras"])
def test_implement_local_policy(domain):
    pair = generate(17, domain=domain, n=16, m=6)
    panels = (pair.left, pair.right)
    oracle = JointOracle(*(p.compile() for p in panels))
    for pref in ("both", "total"):
        wins = []
        for agent, panel in zip(oracle.policies(3, first=pref), panels, strict=True):
            mask = 0
            for i in range(16):
                e = Episode(panel, i, 3)
                obs = e.observe()
                while True:
                    action = agent(obs)
                    if isinstance(action, Report):
                        result = e.submit(action)
                        assert result.valid
                        mask |= result.reward << i
                        break
                    obs = e.measure(action)
            wins.append(mask)
        x = oracle.value(3, first=pref)
        assert wins == [x.left, x.right]


def test_bad_requests():
    t = Table(2, (1,))
    with pytest.raises(ValueError):
        JointOracle(t, Table(3, (1,)))
    with pytest.raises(ValueError):
        JointOracle(t, t).value(2, first="both_or_neither")
    for h in (-1, False, 0.5):
        with pytest.raises(ValueError):
            SuccessSets(t).frontier(h)
    with pytest.raises(ValueError):
        SuccessSets(t).policy(1, 1)


def test_all_permutation_mean_is_exact():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.correspondence.train import credits

    r = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], requires_grad=True)
    condition = []
    for order in permutations(range(4)):
        data = credits(r, torch.tensor([order]))
        assert all(not x.requires_grad for x in data.values())
        for i, j in enumerate(order):
            credit = r[0, i, 0] * r[0, j, 1]
            assert credit == data["shuffled"][0, i, 0] == data["shuffled"][0, j, 1]
            assert data["aligned"][0, i, 0] == data["aligned"][0, i, 1] == r[0, i].prod()
        condition.append(data["shuffled"])
    assert torch.equal(torch.stack(condition).mean(0), data["averaged"])


def test_intersection_accounting():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.correspondence.analyze import measures

    wins = np.ones((1, 1, 16, 2), bool)
    wins[0, 0, :4, 0] = False
    wins[0, 0, 12:, 1] = False
    cell = np.asarray([[3, 3, 12, 12, 48, 48] + [1 << i for i in range(6, 16)]])
    stats = measures(wins, np.full_like(wins, 3, dtype=int), cell)
    for k, r in dict(
        both=0.5,
        either=1,
        marginal=0.75,
        independent=0.5625,
        covariance=-0.0625,
        identified=0.375,
        ambiguous=0.125,
        tests=3,
    ).items():
        assert stats[k][0, 0] == r


def test_marginal_optimality_can_exclude_a_better_joint_fixed_batch():
    """Regression for an overbroad description of the constrained reference."""
    import gzip
    import json
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "results/correspondence/data/aperture.jsonl.gz"
    with gzip.open(source) as f:
        design = next(row for row in map(json.loads, f) if row["id"] == "aperture-00017")
    a, b = (Table(16, tuple(design["columns"][s])) for s in ("left", "right"))
    assert [Oracle(t).value(3).solved for t in (a, b)] == [10, 10]
    constrained = JointOracle(a, b).value(3, first="total")
    assert (constrained.total, constrained.both) == (20, 7)
    winners = []
    for t in (a, b):
        cells = Table(16, tuple(t.columns[j] for j in (1, 2, 4))).blocks
        winners.append(sum(v for v in cells if v in t.blocks))
    assert winners[0] == winners[1] == 59915
    assert winners[0].bit_count() == 8
    assert JointOracle(a, b).value(3).both == 9
