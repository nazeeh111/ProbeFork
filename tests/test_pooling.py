"""Independent action-by-action calculation for the pooling intervention."""

import pytest

from probefork import Family, Oracle, seven_pair
from probefork.profiles import _seven_records
from experiments.pooling.population import verify


@pytest.mark.parametrize("domain", ["circuit", "optics"])
@pytest.mark.parametrize("subset", ["equal", "different"])
def test_real_challenge(domain, subset):
    pair = seven_pair(17, domain=domain, subset=subset)
    decoded = Family.from_dict(pair.as_dict())
    decoded.check()
    a, b = decoded.left.compile(), decoded.right.compile()
    # The public presentation changes the test order, polarities and names.
    order = [i for i in range(7) if i != decoded.slot] + [decoded.slot]
    t = [type(u)(u.n, tuple(u.columns[i] for i in order)) for u in (a, b)]
    x, y = verify(*t)
    assert (x == y) == (subset == "equal")
    assert max(x, y) == max(Oracle(table).value(3).solved for table in t)


def test_challenge_population():
    assert len(_seven_records()) == 192
    assert len(set(_seven_records())) == 192
    with pytest.raises(ValueError):
        seven_pair(17, subset="strict")


def literal(net, x):
    """No vectorization across branches or prospective tests."""
    import torch
    import torch.nn.functional as F

    outputs = []
    actions = range(x.root.shape[1])
    for d in range(len(x.root)):
        by_action = []
        for j in actions:
            answers = []
            for b in (0, 1):
                candidates = [a for a in actions if a != j]
                if net.pool in ("eligible", "next", "opposite"):
                    live = [a for a in candidates if x.legal[1][d, j, b, a]]
                    candidates = live or candidates
                messages, scores = [], []
                for a in candidates:
                    v = [F.silu(net.cell(x.root[d, j, b, a, c])) for c in (0, 1)]
                    messages.append(F.silu(net.follow(v[0] + v[1])))
                    if net.pool in ("next", "opposite") and live:
                        weight_b = 1-b if net.pool == "opposite" else b
                        z = [net.middle(x.second[d, j, weight_b, a, c]) for c in (0, 1)]
                        scores.append(z[0] + z[1])
                if scores:
                    weight = torch.stack(scores).flatten().softmax(0)
                    value = sum(w*v for w, v in zip(weight, messages, strict=True))
                elif net.pool == "max":
                    value = torch.stack(messages).amax(0)
                else:
                    value = sum(messages)/len(messages)
                answers.append(net.opening(value).squeeze(-1))
            by_action.append(sum(answers))
        outputs.append(torch.stack(by_action))
    return torch.stack(outputs)


def examples():
    np = pytest.importorskip("numpy", minversion="2")
    from experiments.binding.data import population, project
    from experiments.binding.policy import encode

    toy = np.array([[[0, 0, 0, 1], [1, 0, 1, 1], [1, 1, 0, 1]]], dtype=np.uint8)
    for array in (toy, population(16).bits[:2]):
        yield encode(project(array)), array


@pytest.mark.parametrize("pool", ["mean", "eligible", "next", "opposite", "max"])
def test_pooling_values_and_gradient(pool):
    torch = pytest.importorskip("torch")
    from experiments.binding.policy import integrate, make as prior
    from experiments.pooling.model import make

    for x, _ in examples():
        model = make(233, pool)
        head, *rest = model(x)
        reference = literal(model, x)
        torch.testing.assert_close(reference, head, atol=1e-14, rtol=1e-12)
        if pool == "mean":
            assert torch.equal(head, prior(233)(x)[0])
        expected = integrate((reference, *rest), x)
        value = integrate((head, *rest), x)
        wanted = torch.autograd.grad(expected.sum(), tuple(model.parameters()), retain_graph=True)
        observed = torch.autograd.grad(value.sum(), tuple(model.parameters()))
        for a, b in zip(wanted, observed, strict=True):
            torch.testing.assert_close(a, b, atol=1e-14, rtol=1e-10)


def test_transformations_preserve_the_policy():
    np = pytest.importorskip("numpy", minversion="2")
    torch = pytest.importorskip("torch")
    from experiments.binding import data
    from experiments.binding.policy import encode, integrate
    from experiments.pooling.model import make, POOLS

    for x, arr in examples():
        k = arr.shape[-1]
        order = np.roll(np.arange(k), 1)
        other = encode(data.project(arr[:, ::-1, order] ^ (np.arange(k, dtype=np.uint8) % 2)))
        for pool in POOLS:
            net = make(233, pool)
            with torch.no_grad():
                p, q = net(x), net(other)
                torch.testing.assert_close(p[0][:, order], q[0], atol=1e-14, rtol=1e-12)
                torch.testing.assert_close(integrate(p, x), integrate(q, other),
                                           atol=1e-14, rtol=1e-12)
