"""Test the new policy against complete trajectories, without optimal-value labels."""

from itertools import permutations

import pytest

np = pytest.importorskip("numpy", minversion="2")
torch = pytest.importorskip("torch")
policy = pytest.importorskip("experiments.binding.policy")
data = pytest.importorskip("experiments.binding.data")


def exercise(bits):
    """Sum categorical mass along literal successful paths of each name."""
    triple = data.project(bits)
    x = policy.encode(triple)
    actor = policy.make(233)
    z = actor(x)
    expected = policy.integrate(z, x)
    forecast = []
    for case, rows in enumerate(bits):
        def next_test(history, live):
            if len(live) == 1 or len(history) == 6:
                return float(len(live) == 1)
            choices = []
            for k in range(rows.shape[1]):
                lo = [i for i in live if not rows[i, k]]
                hi = [i for i in live if rows[i, k]]
                if lo and hi:
                    choices.append((k, lo, hi))
            index = (case, *history)
            assert [j for j, _, _ in choices] == x.legal[len(history)//2][index].nonzero().flatten().tolist()
            logits = z[len(history)//2][index]
            actions = [a[0] for a in choices]
            p = logits[actions].softmax(0)
            return sum(p[t] * (next_test((*history, j, 0), lo) + next_test((*history, j, 1), hi))
                       for t, (j, lo, hi) in enumerate(choices))

        forecast.append(next_test((), list(range(len(rows))))/len(rows))
    oracle = torch.stack(forecast)
    torch.testing.assert_close(oracle, expected, atol=1e-14, rtol=1e-14)
    # The three-row toy always stops before the last purchase. Its explicit
    # tree omits the final head, whose derivative is therefore exactly zero.
    grads = torch.autograd.grad(oracle.mean(), tuple(actor.parameters()), retain_graph=True,
                                materialize_grads=True)
    other = torch.autograd.grad(expected.mean(), tuple(actor.parameters()))
    for a, b in zip(grads, other, strict=True):
        torch.testing.assert_close(a, b, atol=1e-13, rtol=1e-12)


def test_integrated_policy_gradients_and_early_stops():
    exercise(data.population(16).bits[:4])
    toy = np.array([[[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 1, 0]]], np.uint8)
    exercise(toy)
    with pytest.raises(ValueError):
        data.project(toy[:, [0, 0, 1]])


def test_unequal_cell_counts_and_legal_assignment():
    pop = data.population(16)
    stats = data.project(pop.bits)
    same = data.equality(stats)
    assert same["total"].all() and not same["joint"].any()
    pair = pop.bits[:2]
    stats = data.project(pair)
    for i, table in enumerate(pair):
        for j, a in permutations(range(5), 2):
            for x in (0, 1):
                for y in (0, 1):
                    mask = (table[:, j] == x) & (table[:, a] == y)
                    winners = 0
                    for k in range(5):
                        if k not in (j, a):
                            for bit in (0, 1):
                                winners += int(np.count_nonzero(mask & (table[:, k] == bit)) == 1)
                    assert stats.h[i, j, x, a, y] == winners
                    assert stats.n[i, j, x, a, y] == int(mask.sum())
    for v in data.VIEWS:
        encoded = policy.encode(stats, v)
        assert torch.equal(encoded.root[0], encoded.root[1]) == bool(same[v][0])
        assert torch.equal(encoded.second, policy.encode(stats, "joint").second)


def test_polarity_test_and_name_permutations():
    bits = data.population(16).bits[:14]
    order = [3, 0, 4, 2, 1]
    flip = np.array([1, 0, 0, 1, 0], dtype=np.uint8)
    changed = bits[:, ::-1, order] ^ flip
    a = data.project(bits)
    b = data.project(changed)
    actor = policy.make(233)
    for view in data.VIEWS:
        orig, mid, final = actor(policy.encode(a, view))
        new, mid2, final2 = actor(policy.encode(b, view))
        torch.testing.assert_close(orig[:, order], new)
        for j, v in enumerate(order):
            for x in (0, 1):
                ox = x ^ int(flip[j])
                torch.testing.assert_close(mid[:, v, ox][:, order], mid2[:, j, x])
                for k, t in enumerate(order):
                    for y in (0, 1):
                        oy = y ^ int(flip[k])
                        torch.testing.assert_close(final[:, v, ox, t, oy][:, order],
                                                   final2[:, j, x, k, y])


def test_sampled_actions_and_rewards_follow_hidden_bits():
    pop = data.population(16)
    ids, rows, noise = data.draws(233, pop.weights, 2)
    chosen = np.repeat(ids[0]*2, 2) + np.tile([0, 1], data.PAIRS)
    tables = pop.bits[chosen]
    x = policy.encode(data.project(tables))
    logits = policy.make(233)(x)
    truth = np.repeat(rows[0], 2)
    values = tables[np.arange(len(tables)), truth]
    steps, reward, logp = policy.interact(logits, x, torch.from_numpy(values).long(),
                                          torch.from_numpy(noise[0]))
    assert torch.isfinite(logp).all()
    for table, bits, actions, win in zip(tables, values, steps.tolist(), reward.tolist(), strict=True):
        keep = np.ones(len(table), bool)
        for j in actions:
            if keep.sum() == 1:
                assert j == -1
            else:
                assert j >= 0 and 0 < table[keep, j].sum() < keep.sum()
                keep &= table[:, j] == bits[j]
        assert win == int(keep.sum() == 1)
