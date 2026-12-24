"""Tests of the conditional message moments and policy information boundary."""

import pytest

np = pytest.importorskip("numpy", minversion="2.0")
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from experiments.incidence import policy as graph  # noqa: E402
from experiments.incidence.rules import PAIRS, PARAMS, design  # noqa: E402
from experiments.incidence.train import episode  # noqa: E402
from experiments.train import read_pairs  # noqa: E402


def test_incidence_statistics_and_message_average():
    rng = np.random.default_rng(92)
    w = rng.normal(size=(17, 6))
    cols = rng.integers(65536, size=(11, 7), dtype=np.uint32)
    live = rng.integers(1, 65536, size=len(cols), dtype=np.uint32)
    x = graph.statistics(cols, live, 2)
    for i, (menu, keep) in enumerate(zip(cols, map(int, live), strict=True)):
        positive = [int(c) & keep for c in menu]
        lits = positive + [c ^ keep for c in positive]
        for j, literal in enumerate(lits):
            rows = [1 << r for r in range(16) if literal & (1 << r)]
            assert x.sizes[i, j].tolist() == [len(rows) / 16, keep.bit_count() / 16, 0.5]
            assert bool(x.legal[i, j % 7]) == (literal not in (0, keep))
            # Direct message construction. Each live row has exactly one
            # incident outcome of each test, including constant columns.
            values = np.array([
                np.mean([w[(v & literal).bit_count()] for v in lits if v & bit], axis=0)
                for bit in rows
            ])
            if not rows:
                assert not x.mean[i, j].any() and not x.moment[i, j].any()
                continue
            y = x.mean[i, j].numpy() @ w
            z = np.diag(w.T @ x.moment[i, j].numpy() @ w)
            np.testing.assert_allclose(y, values.mean(axis=0), atol=2e-7)
            np.testing.assert_allclose(z, (values**2).mean(axis=0), atol=2e-7)


def test_symmetries_and_pooling_on_actual_circuits():
    design()
    _, pairs = read_pairs(PAIRS)
    cols = pairs[:64].reshape(128, 7)
    live = np.full(128, 65535, dtype=np.uint32)
    x = graph.statistics(cols, live, 4)
    b = graph.make(408, pooled=True)
    a = graph.make(408)
    assert sum(p.numel() for p in a.parameters()) == PARAMS
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert torch.equal(x.mean[::2], x.mean[1::2])
    assert not torch.equal(x.moment[::2], x.moment[1::2])
    with torch.inference_mode():
        assert torch.equal(b(x)[::2], b(x)[1::2])
        assert not torch.equal(a(x)[::2], a(x)[1::2])
    rng = np.random.default_rng(223)
    perm = rng.permutation(7)
    flip = rng.integers(2, size=7, dtype=np.uint32) * 65535
    candidates = rng.permutation(16)

    def relabel(data):
        out = np.zeros_like(data)
        for k, pos in enumerate(candidates.tolist()):
            out |= ((data >> pos) & 1) << k
        return out

    live &= cols[:, 3]
    live[live == 0] = 65535
    x = graph.statistics(cols, live, 3)
    other = graph.statistics(relabel(cols[:, perm] ^ flip), relabel(live), 3)
    idx = np.concatenate([perm, perm + 7])
    idx = (idx + np.tile(flip > 0, 2) * 7) % 14
    for before, after in zip(x[:3], other[:3], strict=True):
        assert torch.equal(before[:, idx], after)
    assert torch.equal(x.legal[:, perm], other.legal)
    with torch.inference_mode():
        torch.testing.assert_close(a(x)[:, perm], a(other), rtol=0, atol=1e-7)


def test_padding_is_inert_and_masked_observations_rejected():
    cols = np.zeros((3, 7), dtype=np.uint32)
    truth = np.array([0, 15, 10], dtype=np.uint32)
    learner = graph.make(408)
    wins, logp, entropy, tests, live = episode(learner, cols, truth, 3, torch.zeros(3, 3, 7))
    assert wins.tolist() == [1, 1, 1]
    assert not logp.any() and not entropy.any()
    assert (tests == -1).all() and (live == 65535).all()
    (logp + entropy).sum().backward()
    assert all(not v.grad.any() for v in learner.parameters())
    for c, s, b in [
        (cols, live, True),
        (cols, live, 5),
        (cols.astype(float), live, 2),
        (cols, live * 0, 1),
        (cols + 65536, live, 1),
        (cols, live[1:], 1),
        (cols[:, :0], live, 1),
    ]:
        with pytest.raises(ValueError):
            graph.statistics(c, s, b)
