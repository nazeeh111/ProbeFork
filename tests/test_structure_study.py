"""Verify the source controls, including their exact observational equivalence."""

from fractions import Fraction
from functools import lru_cache

import pytest

from probefork import Utility

np = pytest.importorskip("numpy", minversion="2")
torch = pytest.importorskip("torch")
source = pytest.importorskip("experiments.structure.data")
train = pytest.importorskip("experiments.structure.train")
deploy = pytest.importorskip("experiments.structure.evaluate")
analysis = pytest.importorskip("experiments.structure.analyze")


@lru_cache
def archive():
    return train.load(source.ROOT/"results/placement/deployment/aperture.npz")


def test_pool_controls():
    data = archive()
    x = data["columns"][:32].astype(np.int64)
    v = source.derived(x)
    assert tuple(v) == source.POOLS
    assert np.array_equal(x, v["circuit"])
    assert np.array_equal(x[:, 0], v["fixed"][:, 0])
    assert np.array_equal(x[:, 0], v["fixed"][:, 1])
    assert np.all((v["iid"][:, 0] != v["iid"][:, 1]).sum(-1) == 1)
    for i in range(len(x)):
        for j in range(7):
            def outcomes(p):
                u, w = map(int, p[i, :, j])
                return sorted(((u >> n) & 1, (w >> n) & 1) for n in range(16))
            assert outcomes(x) == outcomes(v["shuffle"])
    assert np.any(x != v["shuffle"])
    with pytest.raises(ValueError):
        source.derived(v["fixed"])


def test_hand_and_flat_coincide_on_training_inputs_only():
    for n in range(1, 17):
        assert Fraction(3, 2*n) + Fraction(2*n, 2*n)-2 == Fraction(3, 2*n)-1
    assert Utility(3, 1, -2).sign.counterexample(2) is None
    assert Utility(3, 0, -1).sign.counterexample(2) == (2, 0)
    boards = source.derived(archive()["columns"][:10].astype(np.int64))
    bank = train.geometry(boards["fixed"])
    assert all(torch.all(x[..., 2][x[..., 0] > 0] == 1.) for x in bank.features)


def test_small_circuit_training_rounds():
    old = list(source.catalog.records(source.ROOT/"results/unknown/data/train.jsonl.gz"))
    inputs = source.controls(old[:32])
    draws = train.schedules(281, 2, 32)["natural"]
    for label, columns in inputs.items():
        bank = train.geometry(columns)
        for mode in source.METHODS:
            model = train.actors(281, mode)
            start = model.weight.detach().clone()
            history = train.learn(model, bank, mode, draws)
            assert not torch.equal(model.weight.detach(), start)
            assert history["rewards"].shape == (2, 64 if mode == "sample" else 32)
            if label == "fixed":
                # With every setting copied, the second input and bias have equal gradients.
                for step in ("first", "last"):
                    assert abs(history[step][1]-history[step][2]) < 1e-11


def test_previous_placement_records_replay():
    a = archive()
    keys = ["plan-26001", "sample-26001", "hand"]
    models = {}
    for key in keys[:-1]:
        r = train.load(source.ROOT/f"results/placement/fit/{key}.npz")
        models[key] = Utility(*r["weight"][0].tolist(), r["bias"].item())
    models["hand"] = Utility(3, 1, -2)
    idx = [a["roster"].tolist().index(k) for k in keys]
    mini = {k: a[k][:12] for k in ("columns", "priority")}
    mini["forced"] = a["forced"][:6]
    result = deploy.decide(mini, models, 1, chunk=2)
    for name in ("live", "actions", "spent", "specimen"):
        assert np.array_equal(result[name], a[name][idx, :12].transpose(1, 0, 2))


def test_every_seed_and_method_included(monkeypatch):
    weights = {"weight": np.array([[2., .37]]), "bias": np.array([-.2])}
    monkeypatch.setattr(deploy, "load", lambda path: weights)
    profiles = deploy.heads(source.ROOT)
    assert len(profiles) == 218
    assert len([name for name in profiles if name.startswith("initial-")]) == 24
    assert list(profiles)[-2:] == ["hand", "flat"]


def test_seed_pair_bootstrap_and_difference_in_differences(monkeypatch):
    monkeypatch.setattr(analysis, "N", 7)
    seeds = source.SEEDS
    keys = [f"{m}-{p}-{s}" for m in source.METHODS for p in source.POOLS for s in seeds]
    rng = np.random.default_rng(219)
    inputs = {d: dict(roster=np.asarray(keys), specimen=rng.integers(
        0, 2, size=(14, len(keys), 32)).astype(bool)) for d in (1, 2)}
    gains, effects = analysis.changes(inputs)
    assert len(gains) == 14 and effects.shape == (2, 4, 24, 7)
    for i, method in enumerate(source.METHODS):
        for j, seed in enumerate(seeds):
            for k in range(7):
                def value(d, pool):
                    col = keys.index(f"{method}-{pool}-{seed}")
                    return inputs[d]["specimen"][2*k:2*k+2, col].mean()
                first = value(1, "iid") - value(1, "circuit")
                second = value(2, "iid") - value(2, "circuit")
                assert first == effects[i, 1, j, k]
                assert second-first == effects[i, 3, j, k]
    samples = analysis.resample(effects, 71)
    for draw, seed, pair in zip(samples["draws"], samples["seeds"], samples["pairs"], strict=True):
        expected = effects[:, :, seed, :][:, :, :, pair].mean((-1, -2))
        np.testing.assert_allclose(draw, expected, atol=1e-14, rtol=0)
