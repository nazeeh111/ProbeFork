"""First-purchase information, larger catalogs, complete decision trees and costs."""

import itertools

import pytest

from probefork import Oracle, Selector, Table
from probefork.realize import seed


def test_seven_tests_can_change_both_the_count_and_the_required_start():
    a, b = seed("different-starts")
    assert a.n == b.n == 38 and a.m == b.m == 7
    # The portable scorer accepts candidate counts beyond the native kernel.
    for t in (a, b):
        s = Selector(t)
        assert len(s.features(t.full, 3, 0)) == 34
        with pytest.raises(ValueError):
            Selector(Table(t.n, t.columns * 4))
    assert [[p.solved for p in Oracle(t).q(3)] for t in (a, b)] == [
        [2, 2, 2, 2, 3, 2, 2],
        [2, 2, 2, 2, 3, 2, 4],
    ]
    assert all(Oracle(t).fixed(3)[0] == 1 for t in (a, b))


@pytest.mark.parametrize("name", ["same-rows", "ratio", "different-starts"])
def test_priority_engine_matches_literal_two_branch_replanning(name):
    np = pytest.importorskip("numpy", minversion="2")
    from experiments.namedsix import evaluate as ev, graphs as graph

    if not ev.LIB.exists() or ev.LIB.stat().st_mtime_ns < ev.SOURCE.stat().st_mtime_ns:
        pytest.skip("build the namedsix engine first")
    arms = seed(name)
    q = tuple(tuple(z.solved for z in Oracle(t).q(3)) for t in arms)
    pool = graph.FeatureBank()
    data = graph.graph([graph.Record(1, arms, q)], pool)
    m = arms[0].m
    # One constant scorer forces ties on all legal actions. A nonuniform
    # pattern exercises order propagation when only some states have ties.
    rng = np.random.default_rng(195)
    scores = dict(
        names=np.array(["zero", "uneven"]),
        logits=np.stack([np.zeros(len(pool.codes)), rng.integers(4, size=len(pool.codes))]),
    )
    out = ev.calculate(data, scores)
    assert out["events"].shape[-1] == 6
    for a, t in enumerate(arms):
        lookup = {
            (int(live), int(h)): j
            for j, (owner, live, h) in enumerate(
                zip(data["owner"], data["live"], data["h"], strict=True)
            )
            if owner == a
        }
        for j, order in enumerate(itertools.permutations(range(m))):
            if j % 127 and j not in (1, 2, 4, 37):
                continue
            for policy in range(4):

                def run(live, h, replan):
                    if live.bit_count() == 1 or h == 0:
                        return -1, int(live.bit_count() == 1), 0

                    def choose(test, use_rollout):
                        side = live & t.columns[test]
                        children = (
                            run(side, h - 1, use_rollout),
                            run(live ^ side, h - 1, use_rollout),
                        )
                        return (
                            test,
                            sum(z[1] for z in children),
                            live.bit_count() + sum(z[2] for z in children),
                        )

                    if replan:

                        def rank(test):
                            n = (live & t.columns[test]).bit_count()
                            return choose(test, False)[1], min(n, live.bit_count() - n)

                        moved = max((test for test in order if test in t.splitters(live)), key=rank)
                    else:
                        mask = int(out["ties"][policy, lookup[live, h]])
                        moved = next(test for test in order if mask >> test & 1)
                    return choose(moved, replan)

                expected = run(t.full, 3, False) + run(t.full, 3, True)
                assert tuple(out["events"][policy, a, j]) == expected
    damaged = out["ties"].copy()
    damaged[0, 0] = 0
    with pytest.raises(ValueError, match="invalid graph"):
        ev.engine(out["nodes"], out["live"], damaged, 2)


def test_same_features_as_training():
    pytest.importorskip("numpy", minversion="2")
    from experiments import native
    from experiments.namedsix.graphs import parity

    if (
        not native.OBJECT.exists()
        or native.OBJECT.stat().st_mtime_ns < native.SOURCE.stat().st_mtime_ns
    ):
        pytest.skip("build the training kernels first")
    assert parity() == 1328
