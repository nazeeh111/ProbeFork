"""Direct conditional payoff, feature and gradient checks on circuit instances."""

from itertools import islice
from pathlib import Path

import pytest

from probefork import Table, UnknownEpisode

np = pytest.importorskip("numpy", minversion="2")
torch = pytest.importorskip("torch")
catalog = pytest.importorskip("experiments.catalog")
PAIRS = pytest.importorskip("experiments.unknown.data").PAIRS
net = pytest.importorskip("experiments.unknown.model")

ROOT = Path(__file__).resolve().parents[1]


def train():
    path = ROOT / "results/unknown/data/train.jsonl.gz"
    rows = islice(catalog.records(path), 32)
    return np.array([[r["columns"][a] for a in PAIRS] for r in rows])


def swap(x, idx):
    return sum(((x >> j) & 1) << i for i, j in enumerate(idx))


def test_presentation_and_alignment():
    x = train()
    full = net.encode(x)
    masked = net.encode(x, masked=True)
    idx = np.random.default_rng(321).permutation(16)
    relabeled = swap(x, idx)
    for y in (x[:, ::-1], relabeled):
        b = net.encode(y)
        for a, c in zip(full.features, b.features, strict=True):
            assert torch.equal(a, c)
        for a, c in zip(full.credits, b.credits, strict=True):
            assert torch.equal(a, c)
    mixed = x.copy()
    mixed[:, 1] = relabeled[:, 1]
    partial = net.encode(mixed, masked=True)
    for a, c in zip(masked.features, partial.features, strict=True):
        assert torch.equal(a, c)
    assert any(not torch.equal(a, c) for a, c in zip(full.features, net.encode(mixed).features))
    assert any(not torch.equal(a, c) for a, c in zip(full.credits, partial.credits))

def test_sampled_score_controls_and_cost():
    columns = train()
    bank = net.encode(columns)
    logits = net.scores(net.make(257), bank)
    _, names, noise = net.draws(257, 1, 32)
    for target in ("specimen", "assisted", "joint"):
        purchases, earned, logp = net.interact(logits, bank, net.OUTCOME[target], names[0], noise[0])
        for i in range(64):
            k, arm = divmod(i, 2)
            ts = tuple(Table(16, list(map(int, c))) for c in columns[k])
            ep = UnknownEpisode(ts, arm, names[0, k].item(), 3, target=target)
            record = ep.observe()
            total = 0
            for d, j in enumerate(purchases[i].tolist()):
                cols = record.table.splitters(record.live)
                if not cols:
                    assert j == -1
                    continue
                assert j in cols
                seen = sum(1 << a for a, _ in record.history)
                ones = sum(b << a for a, b in record.history)
                values = logits[d][k, net.LEVELS[d].index((seen, ones)), list(cols)]
                y = values + noise[0, k, arm, d, list(cols)]
                assert j == cols[y.argmax().item()]
                total += values.log_softmax(-1)[cols.index(j)].item()
                record = ep.measure(j)
            result = ep.submit(record.prove())
            assert result.valid and result.reward == earned[i].item()
            assert result.spent == int((purchases[i] >= 0).sum())
            assert total == pytest.approx(logp[i].item(), abs=1e-13)


def test_direct_gradient_of_all_conditional_expectations():
    # Enumerate ordered adaptive paths without the production transition arrays.
    bank, model = net.encode(train()[:1]), net.make(257)
    rows = bank.bits[0].tolist()
    logits = net.scores(model, bank)

    def visit(ids, tests, history):
        d = len(history)
        legal = [j for j in tests if len({rows[i][j] for i in ids}) == 2]
        if not legal or d == 3:
            u = len({i % 16 for i in ids}) == 1
            v = sum(sum(i//16 == s for i in ids) == 1 for s in range(2))
            w = len({tuple(rows[i]) for i in ids}) == 1
            return torch.tensor([len(ids)*u, v, len(ids)*w], dtype=torch.float64)
        seen = sum(1 << j for j, _ in history)
        ones = sum(b << j for j, b in history)
        y = logits[d][0, net.LEVELS[d].index((seen, ones)), legal].softmax(-1)
        return sum(y[k]*visit([i for i in ids if rows[i][j] == b],
                              tests-{j}, (*history, (j, b)))
                   for k, j in enumerate(legal) for b in range(2))

    direct = visit(list(range(32)), set(range(7)), ())/32
    params = list(model.parameters())
    for k, reference in enumerate(direct):
        predicted = net.expectation(logits, bank, k)[0]
        assert abs(predicted.item()-reference.item()) < 1e-14
        grads = [torch.autograd.grad(y, params, retain_graph=True) for y in (predicted, reference)]
        for a, b in zip(*grads, strict=True):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=0)
