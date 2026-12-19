"""Small independently checkable examples for the transfer replication."""

import gzip
import importlib
import json

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
OBJECT = importlib.import_module("experiments.native").OBJECT
exp = importlib.import_module("tools.retrain")

needs_kernel = pytest.mark.skipif(
    not OBJECT.exists(), reason="Build experiments.native for rollout tests"
)


def test_replay_requires_a_complete_signature_class():
    columns = np.array([[0xAAAA, 0xCCCC, 0xF0F0, 0xFF00, 0, 0, 0]], np.uint32)
    actions = np.tile(np.arange(4, dtype=np.int8), (1, 16, 1))
    responses, live, status = exp.replay(columns, 4, actions)
    np.testing.assert_array_equal(live[0], 2 ** np.arange(16))
    np.testing.assert_array_equal(responses[0], (np.arange(16)[:, None] >> np.arange(4)) & 1)
    assert (status == 1).all()

    actions[..., 3] = -1
    _, live, status = exp.replay(columns, 3, actions)
    assert (status == 0).all()
    assert live[0, 0] == 257  # Rows 0 and 8 can still be separated.
    with pytest.raises(ValueError, match="Premature"):
        exp.replay(columns, 4, actions)
    columns[0, 3] = 0
    _, live, status = exp.replay(columns, 3, actions)
    assert live[0, 0] == 257 and (status == 2).all()
    actions[0, 0, 0] = 1
    with pytest.raises(ValueError, match="Inconsistent"):
        exp.replay(columns, 3, actions)


def test_partner_changes_sample_gradient_and_shared_noise_can_bias_it():
    # Two Bernoulli policies with the same action probability. Reward equals
    # action, so the true derivative with respect to the logit is p(1-p).
    actions = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float64)
    p = 0.25
    scores = actions - p
    ordinary = scores * exp.advantage(actions, 0.375, 0.0)
    paired = scores * exp.advantage(actions, 0.375, 0.5)
    assert not torch.equal(ordinary, paired)
    independent = torch.where(actions.bool(), p, 1 - p).prod(dim=1).double()
    expected = torch.full((2,), p * (1 - p), dtype=torch.float64)
    torch.testing.assert_close(independent @ ordinary, expected)
    torch.testing.assert_close(independent @ paired, expected)
    identical = torch.tensor([1 - p, 0, 0, p], dtype=torch.float64)
    torch.testing.assert_close(identical @ paired, 0.5 * expected)


def test_common_draws_across_estimators_and_separate_noise_between_arms():
    a = exp.streams(709, 19, steps=3)
    b = exp.streams(709, 19, steps=3)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert not np.array_equal(a["gumbel"][:, :, :, 0], a["gumbel"][:, :, :, 1])
    assert not np.array_equal(a["truth"], exp.streams(727, 19, steps=3)["truth"])


def test_crossed_bootstrap_draws_whole_rows_and_columns():
    values = np.array([[0.0, 0.5, 0.75], [0.5, 0.0, -0.25]])
    actual = exp.crossed(values, 499, 9)
    rng = np.random.default_rng(9)
    seeds = rng.integers(2, size=(499, 2))
    systems = rng.integers(3, size=(499, 3))
    distribution = [values[np.ix_(i, j)].mean() for i, j in zip(seeds, systems, strict=True)]
    assert actual["difference"] == values.mean()
    np.testing.assert_allclose(actual["interval_97.5"], np.quantile(distribution, [0.0125, 0.9875]))
    assert exp.crossed(np.zeros((2, 3)), 50)["interval_97.5"] == [0.0, 0.0]


def test_summary_keeps_arms_and_budgets_together():
    # Three systems. For paired, only one budget, one arm and one system
    # succeed. The conventional success is on the opposite arm of that system.
    diagnosis = np.zeros((3, 2, 3, 2, 16), np.uint8)
    diagnosis[2, 0, 2, 0, :] = 2
    diagnosis[1, 1, 2, 1, :] = 1
    sample = {"diagnosis": diagnosis, "actions": np.zeros((*diagnosis.shape, 4), np.int8)}
    stats = dict.fromkeys(("episodes", "queries", "solved", "seconds", "cpu_seconds"), 1)
    summary = exp.summarize(
        [sample] * len(exp.SEEDS), [{"paired": stats, "standard": stats}] * len(exp.SEEDS)
    )
    paired = summary["policies"]["paired"]
    assert paired["by_budget"] == [1 / 6, 0.0]
    assert paired["success"] == paired["class"] == 1 / 12
    assert summary["contrasts"]["paired_minus_standard"]["interval_97.5"] == [0.0, 0.0]


def test_population_rejects_overlap_and_mismatched_refinement(tmp_path):
    spec = {
        "domain": "optics",
        "mode": "train",
        "kind": "paired",
        "n": 16,
        "m": 6,
        "budget": 3,
        "count": 1,
        "start": 500,
    }
    item = dict(
        spec,
        id="test-00000",
        seed=500,
        system="a",
        invariants={"left": "b", "right": "c"},
        family={"base": {"hypotheses": [None] * 16}},
        columns={"left": [1, 2, 0, 0, 0, 0, 0], "right": [1, 3, 0, 0, 0, 0, 0]},
    )
    path = tmp_path / "test.jsonl.gz"
    path.write_bytes(gzip.compress(json.dumps(item).encode()))
    seen = set()
    exp.population(path, spec, seen)
    with pytest.raises(ValueError, match="Repeated"):
        exp.population(path, spec, seen)
    item["columns"]["right"][1] = 4
    path.write_bytes(gzip.compress(json.dumps(item).encode()))
    with pytest.raises(ValueError, match="partitions"):
        exp.population(path, spec, set())


@needs_kernel
def test_greedy_ties_stopping_padding_and_score_gradient():
    class TwoQueries(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.zeros(7))

        def forward(self, features, mask):
            return self.logits.expand_as(mask).masked_fill(~mask, -1e9)

    model = TwoQueries()
    # Query 0 isolates truth 0. Query 1 isolates the class {1,2}.
    columns = np.array([[1, 6, 0, 0, 0, 0, 0]], np.uint32)
    paths = exp.greedy(model, columns, 4)
    np.testing.assert_array_equal(paths[0, 0], [0, -1, -1, -1])
    np.testing.assert_array_equal(paths[0, 1:], np.tile([0, 1, -1, -1], (15, 1)))
    _, live, status = exp.replay(columns, 4, paths)
    assert tuple(live[0, :4]) == (1, 6, 6, 65528)
    assert tuple(status[0]) == (1,) + (2,) * 15

    pair = np.stack([columns, columns], axis=1)
    noise = np.zeros((4, 1, 2, 7), np.float32)
    noise[0, 0, 1, 1] = 1
    trace, reward, logp, entropy = exp.sample(model, pair, np.array([0]), 4, noise)
    np.testing.assert_array_equal(trace, [[0, -1, -1, -1], [1, 0, -1, -1]])
    assert reward.tolist() == [[1, 1]]
    torch.testing.assert_close(-logp, torch.full((2,), float(np.log(2))))
    torch.testing.assert_close(-logp, entropy)
    logp[0].backward()
    torch.testing.assert_close(model.logits.grad, torch.tensor([0.5, -0.5, 0, 0, 0, 0, 0]))
