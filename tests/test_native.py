"""Differential tests of the fast path against public reference semantics."""

from random import Random

import pytest

np = pytest.importorskip("numpy")
from probefork import Oracle, Table, generate
from probefork.policies import Planner
from experiments import native


pytestmark = pytest.mark.skipif(
    not native.OBJECT.is_file(), reason="run python -m experiments.native"
)


def test_native_oracle_random_tables():
    rng = Random(815)
    for n in [4, 8, 14]:
        sets = [Table(n, tuple(rng.randrange(1 << n) for _ in range(6))) for _ in range(20)]
        for b in (1, 2, 3):
            for skip in (-1, 3):
                q, cost, fixed, mask = native.oracle(
                    n, [t.columns for t in sets], b, fixed=skip < 0, skip=skip
                )
                for i, t in enumerate(sets):
                    filtered = Table(n, tuple(c for j, c in enumerate(t.columns) if j != skip))
                    o = Oracle(filtered, t.blocks)
                    ref = [o.value(b), *o.q(b)]
                    keep = [k for k in range(t.m + 1) if skip < 0 or k != skip + 1]
                    assert q[i, keep].tolist() == [u.solved for u in ref]
                    assert cost[i, keep].tolist() == [-u.neg_cost for u in ref]
                    if skip < 0:
                        count, subset = o.fixed(b)
                        assert fixed[i] == count
                        assert mask[i] == sum(1 << j for j in subset)


def test_every_classical_decision():
    tables = [
        generate(i, n=16, m=6, domain="optics" if i % 2 else "circuit").base.compile()
        for i in range(12)
    ]
    cols = [t.columns for t in tables]
    b = 4
    _, _, _, masks = native.oracle(16, cols, b, fixed=True)
    for method in native.CLASSICAL:
        action = native.actions(16, cols, b, method, masks)
        for i, t in enumerate(tables):
            plan = Planner(t, method, b)
            for row in range(t.n):
                s = t.full
                for j, actual in enumerate(action[i, row]):
                    expected = plan.choose(s, b - j)
                    assert actual == (-1 if expected is None else expected)
                    if actual == -1:
                        assert (action[i, row, j:] == -1).all()
                        break
                    col = t.columns[actual]
                    s &= col if t.read(row, int(actual)) else ~col


def test_feature_invariance_and_matched_prefix():
    for i in (2, 5, 9, 17):
        f = generate(300000 + i, n=16, m=6)
        t, u = f.left.compile(), f.right.compile()
        perm = Table(16, tuple(int(f"{t.full ^ c:016b}"[::-1], 2) for c in reversed(t.columns)))
        x, mask = native.inputs(t.n, [t.columns, u.columns, perm.columns], 3)
        assert np.all((x >= 0) & (x <= 1))
        np.testing.assert_array_equal(x[0], x[2, ::-1])
        np.testing.assert_array_equal(x[0][:, native.PAIRWISE], x[1][:, native.PAIRWISE])
        assert mask.all()


def test_trajectory_replay_catches_private_choice():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.evaluate import replay

    a = np.asarray([[3, 5, 6]], np.uint32)
    p = np.array([[[0, 1], [0, 1], [0, 1], [0, 1]]], dtype=np.int8)
    live, cell, spent = replay(4, a, p)
    assert (live == cell).all()
    assert (spent == 2).all()
    p[0, 1, 1] = 2
    with pytest.raises(ValueError, match="unavailable observations"):
        replay(4, a, p)
    p[:] = 0
    with pytest.raises(ValueError, match="non-informative"):
        replay(4, a, p)


def test_gradient_control_uses_identical_exposures(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.train import train
    import json

    torch.set_num_threads(1)
    tables = [
        [f.left.compile().columns, f.right.compile().columns]
        for f in [generate(i, n=16, m=6) for i in range(12)]
    ]
    pairs = np.asarray(tables, dtype=np.uint32)
    initial = []
    for mode in ("paired", "standard", "shuffled"):
        train(mode, 31, 16, pairs, tmp_path, batch=8, steps=3)
        initial.append(json.loads((tmp_path / f"{mode}-31.jsonl").read_text().splitlines()[1]))
    assert len({x["exposure"] for x in initial}) == 1
    assert len({x["trace"] for x in initial}) == 1
    assert len({x["grad"] for x in initial}) == 3
