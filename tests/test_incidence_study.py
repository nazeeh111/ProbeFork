"""Mutate actual training inputs and check the information and scoring paths."""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy", minversion="2")
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

train = pytest.importorskip("experiments.incidence.train")
audit = pytest.importorskip("experiments.incidence.training_audit")
study = pytest.importorskip("experiments.incidence.evaluate")
analysis = pytest.importorskip("experiments.incidence.analyze")
model = pytest.importorskip("experiments.incidence.policy")
native = pytest.importorskip("experiments.native")
merge = pytest.importorskip("experiments.merge")
rules = pytest.importorskip("experiments.incidence.rules")
START = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pilot():
    _, pairs = train.read_pairs(rules.PAIRS)
    config = rules.configuration("paired", 408, 8)
    policy, logs, trace = train.optimize(config, pairs, pilot=True)
    logs[-1]["weights"] = "test checkpoint"
    return pairs, config, policy, logs, trace


def test_fresh_budget_ledger_and_broken_trajectories(pilot):
    pairs, cfg, _, h, original = pilot
    row = audit.verify(pairs, cfg, h, original)
    assert row["episodes"] == 768 and row["padded"] == 2688
    assert row["measured"] == int((original["tests"] >= 0).sum())
    edits = [
        ("truth", (1, 0), 17),
        ("ids", (1, 0), -1),
        ("tests", (0, 0, 0), 7),
        ("tests", (0, 0, 3), 0),
        ("tests", (0, 0, 0), -1),
        ("live", (0, 0), 0),
        ("reward", (0, 0), 3),
        ("multiplier", (0, 0), 3),
    ]
    for k, idx, value in edits:
        altered = dict(original, **{k: original[k].copy()})
        altered[k][idx] = value
        with pytest.raises(ValueError):
            audit.verify(pairs, cfg, h, altered)
    log = [dict(entry) for entry in h]
    log[1]["baseline"] = 0.51
    with pytest.raises(ValueError, match="baseline"):
        audit.verify(pairs, cfg, log, original)


def test_batch_sizes_and_conditional_live_sets(pilot):
    pairs, _, actor, _, _ = pilot
    cols = pairs[:6].reshape(12, 7)
    agents = {"paired": actor.eval().double(), "pooled": model.make(408, True).eval().double()}
    whole = study.learned(agents, cols, 4)
    chunked = study.learned(agents, cols, 4, block_size=5)
    assert all(np.array_equal(x, y) for x, y in zip(whole, chunked, strict=True))
    traces, ends, scores = whole
    assert np.array_equal(scores[1, ::2], scores[1, 1::2])
    for moves, leaves in zip(traces, ends, strict=True):
        live, _, costs = study.replay(16, cols, moves)
        assert np.array_equal(live, leaves)
        assert np.all(costs <= 4)
        bad = moves.copy()
        bad[1, 15, 0] = (bad[1, 0, 0] + 1) % 7
        with pytest.raises(ValueError, match="unavailable"):
            study.replay(16, cols, bad)
        # Direct row filtering must agree even when an action is skipped.
        for x, history, masks in zip(cols, moves, leaves, strict=True):
            for i, path in enumerate(history):
                subset = 65535
                for j in path:
                    if j >= 0:
                        column = int(x[j])
                        subset &= column if column >> i & 1 else 65535 ^ column
                assert subset == masks[i]


@pytest.mark.skipif(not native.OBJECT.exists(), reason="needs python -m experiments.native")
def test_endpoints_identity_and_inconsistent_cost_rejection(pilot):
    pairs = pilot[0][:8]
    agents = {
        f"{label}:408": model.make(408, label == "pooled").double().eval()
        for label in ("initial", "paired", "own", "pooled")
    }
    arms, changed = study.matches(agents, pairs, 3)
    fields = {k: np.stack([part[k] for part in arms]) for k in arms[0] if k != "names"}
    data = dict(
        arms=np.array(rules.ARMS), names=arms[0]["names"], ids=np.arange(8),
        original=pairs, columns=pairs, perm=np.tile(np.arange(7), (8, 1)),
        distinct=changed, **fields,
    )
    actual, information = analysis.metrics(data, 3, (408,), 8)
    assert (actual["switch"][3] == 0).all()
    assert np.array_equal(actual["success"], actual["identified"] + actual["ambiguous"])
    assert information["systems"] == 8
    assert (actual["opening"] >= actual["success"]).all()
    for key, problem in [("spent", "charge"), ("perm", "test"), ("live", "terminal")]:
        corrupted = {**data, key: np.zeros_like(data[key])}
        with pytest.raises(ValueError, match=problem):
            analysis.metrics(corrupted, 3, (408,), 8)


def test_analysis_on_fixed_contributions():
    z = np.linspace(-1.0, 1.0, 8)[None, :]
    c = analysis.contrast("pooled", z, (408,), smoke=True)
    assert abs(c["difference"]) < 1e-12 and "lo" not in c
    with pytest.raises(ValueError, match="seed by system"):
        analysis.contrast("own", z.T, (408,), smoke=True)
    with pytest.raises(ValueError, match="contrast"):
        analysis.contrast("other", z, (408,), smoke=True)
    assert rules.LEVEL == 1 - 0.05 / 3
    assert rules.TRIAL == (408,) and rules.SEEDS == tuple(range(18101, 18117))
    assert rules.DRAWS == 30_000 and rules.GENERATOR == 973151
