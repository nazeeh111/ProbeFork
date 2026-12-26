"""Compare gradients and Bellman values with an independent, literal computation."""

from functools import cache
from itertools import islice
from math import tanh

import pytest

np = pytest.importorskip("numpy", minversion="2")
torch = pytest.importorskip("torch")
net = pytest.importorskip("experiments.placement.model")
fit = pytest.importorskip("experiments.placement.train")
base = pytest.importorskip("experiments.unknown.model")


def sample():
    return fit.examples(islice(fit.catalog.records(fit.DATA/"train.jsonl.gz"), 4))


def test_first_choice_alias_and_masks():
    inputs = sample()
    raw = net.banks(inputs)
    for kind, data in raw.items():
        assert torch.equal(data.features[0][::2], data.features[0][1::2])
        assert torch.equal(data.legal[0][::2], data.legal[0][1::2])
        if kind == "masked":
            assert all(torch.equal(x[::2], x[1::2]) for x in data.features)
        else:
            assert not torch.equal(data.features[1][::2], data.features[1][1::2])
    assert torch.equal(raw["scalar"].credits[-1], raw["masked"].credits[-1])
    assert not torch.equal(raw["scalar"].credits[-1][::2, :, 0],
                           raw["scalar"].credits[-1][1::2, :, 0])
    assert torch.equal(raw["scalar"].credits[-1][::2, :, 1:],
                       raw["scalar"].credits[-1][1::2, :, 1:])


def test_schedule_uses_identical_examples_and_randomness():
    schedules = net.schedules(781, steps=10)
    a, b = schedules["together"], schedules["apart"]
    assert torch.equal(b.indices[::2] ^ 1, b.indices[1::2])
    assert torch.equal(a.indices[:, ::2] ^ 1, a.indices[:, 1::2])
    for x, y in zip(a, b, strict=True):
        reordered = x.reshape(5, net.BATCH, 2, -1).transpose(1, 2).reshape(y.shape)
        assert torch.equal(reordered, y)


def manual(arms, coeff, horizon):
    a, b, c = coeff

    @cache
    def cell(worlds, depth):
        live = len(worlds)
        if not live:
            return 0.
        both = live-len({i % 16 for i in worlds})
        if depth:
            candidates = [choice(worlds, depth, j) for j in range(7)]
            if max(candidates) > -float("inf"):
                return max(candidates)
        return live*3*tanh(4*(a/live+b*2*both/live+c))

    def choice(worlds, depth, j):
        groups = [[], []]
        for i in worlds:
            groups[(int(arms[i//16, j]) >> (i % 16)) & 1].append(i)
        if not all(groups):
            return -float("inf")
        return sum(cell(tuple(g), depth-1) for g in groups)

    return [choice(tuple(range(32)), horizon, j) for j in range(7)]


@pytest.mark.parametrize("mode", ["near", "next", "plan"])
def test_planner_and_gradient(mode):
    arms = sample()
    bank = net.geometry(arms)
    actor = net.actors(619, mode)
    with torch.no_grad():
        actor.weight[:] = torch.tensor([[0.89, 0.19]], dtype=torch.float64)
        actor.bias[:] = -0.502
    abc = (*actor.weight.detach().numpy()[0], actor.bias.detach().item())

    def evaluate():
        logits = net.score(actor, bank.features, bank.legal, mode)
        return logits, base.expectation(logits, bank, 0).mean()
    logits, result = evaluate()
    for i, arm in enumerate(arms):
        raw = manual(arm, abc, net.PASSES.get(mode, 3))
        assert np.allclose(raw, logits[0][i, 0].detach().numpy(), rtol=1e-12, atol=1e-12)
    result.backward()
    eps = 1e-6
    for param in actor.parameters():
        for i, grad in enumerate(param.grad.reshape(-1)):
            with torch.no_grad():
                flat = param.reshape(-1)
                v = flat[i].item()
                flat[i] = v+eps
                high = evaluate()[1].item()
                flat[i] = v-eps
                low = evaluate()[1].item()
                flat[i] = v
            assert (high-low)/(2*eps) == pytest.approx(grad.item(), abs=2e-7)
