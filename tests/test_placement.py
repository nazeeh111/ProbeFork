"""Physical correspondence swap, observation laws and the unrestricted fallback."""

from dataclasses import replace

import pytest

from probefork import UnknownOracle
from probefork.placement import Placement, attempt, generate_placement, regret


@pytest.mark.parametrize("domain,seed", [("circuit", 124000022), ("optics", 124000000)])
def test_disjoint_public_openings(domain, seed):
    p = generate_placement(seed, domain=domain, attempts=1)
    placement = Placement.from_dict(p.as_dict())
    assert placement == p
    forced = placement.check()
    assert regret(*forced) == 2
    collection = placement.tables()
    slot = placement.initial.slot
    x, y, z = (collection[k] for k in "xyz")
    assert sorted(y.rows()) == sorted(z.rows())
    assert y != z
    assert sum(i != j for i, j in zip(y.rows(), z.rows(), strict=True)) == 4
    assert (x.columns[slot] ^ y.columns[slot]).bit_count() == (
        x.columns[slot] ^ z.columns[slot]
    ).bit_count()
    for side, arr in enumerate(((x, y), (x, z))):
        planner = UnknownOracle(arr, target="specimen")
        assert tuple(q.solved for q in planner.q(3)) == forced[side]
        total = 0
        for setting in range(2):
            for row in range(16):
                run = placement.episode(side, setting, row)
                obs = run.observe()
                while (j := planner.choose(obs.remaining, obs.live)) is not None:
                    obs = run.measure(j)
                report = run.submit(obs.prove())
                assert report.valid and not report.unjustified
                total += report.reward
        assert total == max(forced[side])
    with pytest.raises(ValueError):
        replace(placement, alternate=placement.initial.right).check()
    with pytest.raises(ValueError):
        placement.episode(True, 0, 0)


def test_fail_closed():
    with pytest.raises(ValueError):
        attempt(2, "iras")
    with pytest.raises(ValueError):
        generate_placement(True)
    with pytest.raises(ValueError):
        generate_placement(1, attempts=0)
    with pytest.raises(LookupError):
        generate_placement(124000000, attempts=1)
