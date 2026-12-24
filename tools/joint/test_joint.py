"""Differential checks and falsification tests for the supplementary joint study."""

from __future__ import annotations

import math
from itertools import permutations, product

import numpy as np
import pytest

from probefork import Observation, Table, verify

from .certify import counterexample, report_conditions
from .evaluate import panel_archives, traverse
from .portable import JointPolicy, deployment
from .referee import examine
from .replay import CrossCheck, traces
from .signals import groups
from .study import DEPLOY, panels
from .tables import check_trace


def specimen():
    return dict(
        temperatures=[-1.25, 0.128],
        scales=[[1.0, -0.75]] * 4,
        membership=[2.0, -3.0, -4.0, -5.0, -2.0],
        verdict=[0.0, 3.0, 2.0, 0.0, 0.0, 0.0, 5.0],
    )


def policy():
    return JointPolicy(deployment(specimen()))


def test_ordinal_specificity():
    """All realized prefixes of one to three tests on all 3 x 3 tables."""
    actor = policy()
    assert min(report_conditions(specimen()).values()) > 0
    assert counterexample(specimen()) == ("none", 0)
    count = 0
    for cols in product(range(8), repeat=3):
        t = Table(3, cols)
        for h in range(1, 4):
            for tests in permutations(range(3), h):
                histories = {tuple((j, t.read(i, j)) for j in tests) for i in range(3)}
                for record in histories:
                    report = actor(Observation(t, record, 0))
                    assert verify(t, record, report, budget=h)
                    count += 1
    assert count > 10000


def test_insufficient_evidence():
    weight = specimen()
    weight["membership"][2] = 0.0
    assert counterexample(weight) == ("set", 2)
    t = Table(2, (2, 2, 0))
    record = ((0, 0), (1, 0))
    bad = JointPolicy(deployment(weight))(Observation(t, record, 0))
    assert bad.candidates == (0, 1)
    assert not verify(t, record, bad, budget=2)
    weight = specimen()
    weight["verdict"][-1] = -5.0
    assert counterexample(weight) == ("split", 2)
    t = Table(2, (0, 2))
    record = ((0, 0),)
    bad = JointPolicy(deployment(weight))(Observation(t, record, 0))
    assert bad.verdict == "ambiguous" and not verify(t, record, bad, budget=1)


@pytest.mark.parametrize("h", [3, 4])
def test_relabeling_inference_and_private_rows(h):
    n, pairs = panels("matched")
    table = Table(n, tuple(map(int, pairs[0, 1])))
    player = policy()
    variant = Table(
        n, tuple(int(f"{table.full ^ x:0{n}b}"[::-1], 2) for x in table.columns)
    )
    left = traverse(table, player, h)
    right = traverse(variant, player, h)
    for original, changed in zip(left, reversed(right), strict=True):
        assert original[2:] == changed[2:]
        assert original[1] == int(f"{changed[1]:0{n}b}"[::-1], 2)
        assert all(
            (x ^ 128) == y for x, y in zip(original[0][:h], changed[0][:h], strict=True)
        )
    rows = [sum((b << j) for j, b in enumerate(row)) for row in table.rows()]
    ones = [tuple(i for i, w in enumerate(rows) if w >> j & 1) for j in range(table.m)]
    separate = CrossCheck(deployment(specimen()), blind=False)
    seq = [z[0] for z in left]
    claims = [z[1:] for z in left]
    traces(separate, (rows, ones), h, seq, claims)
    claims[0] = (claims[0][0] ^ 2, *claims[0][1:])
    with pytest.raises(ValueError, match="report"):
        traces(separate, (rows, ones), h, seq, claims)


def test_initial_acceptance_probability_by_enumeration():
    """Count exact mask-and-verdict actions among all possible grouped samples."""
    table = Table(7, (0b1010111, 0b0010010, 0b1110000, 0b1000100, 0b1010101))
    for tests in permutations(range(5), 3):
        for truth in range(table.n):
            history = tuple((j, table.read(truth, j)) for j in tests)
            code = [
                sum(
                    (table.read(i, j) ^ r) << step
                    for step, (j, r) in enumerate(history)
                )
                for i in range(table.n)
            ]
            possible = sum(1 << i for i, w in enumerate(code) if not w)
            count = max(1, len(table.splitters(possible)))
            for keys in (list(range(table.n)), code, [w.bit_count() for w in code]):
                keys = np.asarray(keys)[None, :]
                k, rep = groups(keys)
                bins = sorted(set(rep[0]))
                assert k[0] == len(bins)
                valid = 0
                for ids in range(1 << len(bins)):
                    prediction = sum(
                        1 << i for i, w in enumerate(rep[0]) if ids >> bins.index(w) & 1
                    )
                    if prediction != possible:
                        continue
                    valid += sum(
                        examine(table, history, prediction, label, 3) >= 0
                        for label in range(table.m + 2)
                    )
                assert valid == count


def test_corrupted_archives_rejected():
    n, pairs = panels("matched")
    pairs = pairs[:2]
    checked = panel_archives({k: policy() for k in DEPLOY}, n, pairs)
    checked["seed"] = np.array(0)
    check_trace(checked, pairs, n, 0)
    for key, index, change in [
        ("purchase", (0, 0, 0, 0, 0, 0), 128),
        ("purchase", (0, 0, 0, 1, 2, 2), 1),
        ("claims", (0, 0, 1, 1, 2), 64),
        ("reward", (0, 0, 0, 1, 1), 1),
        ("masks", (1, 0, 0, 0, 1), 1),
        ("purchase", (1, 1, 1, 0, 0, 3), 1),
    ]:
        mutant = {k: a.copy() for k, a in checked.items()}
        mutant[key][index] ^= change
        with pytest.raises(ValueError):
            check_trace(mutant, pairs, n, 0)


def test_stochastic_set_log_probability_and_gradient():
    torch = pytest.importorskip("torch")
    from .policy import Agent

    torch.set_num_threads(1)
    actor = Agent(1)
    observed = torch.tensor([[0, 1, 2, 0, 1, 2, 1]])
    patterns = torch.tensor([[0, 1, 3, 0, 2, 5, 1]])
    noise = torch.tensor([[0.7, 0.3, -0.1, -0.8, -0.4, 0.6, -0.3]])
    for mode, size, selected in [
        ("row", 7, [True, True, False, False, False, True, False]),
        ("count", 3, [True, True, False, True, True, False, True]),
        ("pattern", 5, [True, True, False, True, False, True, True]),
    ]:
        actor.zero_grad()
        outcome, score = actor.proposal(observed, patterns, mode, noise)
        assert outcome[0].tolist() == selected
        assert score.item() == pytest.approx(-size * math.log(2))
        score.sum().backward()
        grad = actor.membership.grad.tolist()
        if mode == "count":
            assert grad == [0.5, 0.5, -0.5, 0.0, 0.0]
        elif mode == "row":
            assert grad == [0.0, -0.5, 0.0, 0.0, 0.0]
        else:
            assert grad == [0.5, 0.0, 0.0, 0.0, 0.0]


def test_referees_agree_for_all_declared_subsets():
    torch = pytest.importorskip("torch")
    from .sensitivity import independent_reward
    from .train import reward

    torch.set_num_threads(1)
    t = Table(5, (0b10101, 0b01101, 0b01000))
    reports = list(product(range(1 << t.n), range(t.m + 2)))
    masks = np.asarray([r[0] for r in reports], dtype=np.uint32)
    codes = np.asarray([r[1] for r in reports], dtype=np.int64)
    n = len(masks)
    proposal = torch.from_numpy(((masks[:, None] >> np.arange(t.n)) & 1).astype(bool))
    mat = torch.as_tensor(t.rows(), dtype=torch.float64).expand(n, -1, -1)
    for origin in range(t.n):
        for j in range(t.m):
            b = t.read(origin, j)
            observations = np.full((n, 1), b)
            actions = np.full((n, 1), j)
            score = reward(
                mat,
                torch.from_numpy(actions),
                torch.from_numpy(observations),
                proposal,
                torch.from_numpy(codes),
            )
            alt = independent_reward(
                np.tile(t.columns, (n, 1)).astype(np.uint32),
                np.full(n, origin, dtype=np.uint32),
                actions,
                observations,
                masks,
                codes,
                t.n,
            )
            expected = [examine(t, ((j, b),), m, v, 1) for m, v in reports]
            assert score.tolist() == expected == alt.tolist()


def test_checkpoint_noise_independence():
    torch = pytest.importorskip("torch")
    from .policy import Agent, interact
    from .study import matrix

    n, pairs = panels("matched")
    torch.set_num_threads(1)
    weights = specimen()
    model = Agent.from_weights(weights)
    t = matrix(np.repeat(pairs[1, :1], n, axis=0), n)
    reference = interact(model, torch.from_numpy(t), torch.arange(n), 4, "count")
    for mode in ("pattern", "row", "frozen"):
        actual = interact(model, torch.from_numpy(t), torch.arange(n), 4, mode)
        assert all(torch.equal(x, y) for x, y in zip(reference, actual, strict=True))


def test_exact_report_certificate_when_the_asymptotic_limit_ties():
    from .certify import challenge

    z = specimen()
    # Ambiguity and "unresolved 0" have equal slope. The latter's
    # intercept is lower. Every finite cardinality gives strict preference.
    z["verdict"] = [0.0, 3.0, 2.0, 0.0, 2.0, -1.0, 2.0]
    assert report_conditions(z)["tie"] == 0
    assert counterexample(z) == ("none", 0)
    assert challenge(z) is None
    z["verdict"] = [0.0, 3.0, 2.0, 0.0, 2.125, -3.0, 3.0]
    # At size 24 the ambiguity declaration wins the exact score tie.
    assert counterexample(z, limit=24) == ("none", 0)
    assert counterexample(z) == ("same", 25)
    assert challenge(z, limit=25).verdict == "unresolved"


def test_report_certificate_including_ties_on_grid():
    from .certify import challenge

    for options in product((-1.0, 0.0, 1.0), repeat=7):
        z = specimen()
        z["verdict"] = list(options)
        candidate = counterexample(z)
        a, b, c, d, e, f, g = options
        expected = ("none", 0)
        # All slopes lie in the integers, all offsets in [-2,2]. Any
        # eventual failure in this grid has a witness before cardinality 8.
        for size in range(1, 9):
            same = [a * size + b, c * size + d, e * size + f]
            if same.index(max(same)) != int(size > 1):
                expected = ("same", size)
                break
            if size > 1:
                extended = [*same, (e + g) * size + f]
                if extended.index(max(extended)) != 3:
                    expected = ("split", size)
                    break
        assert candidate == expected
        assert (challenge(z) is None) == (expected[0] == "none")


def test_activation_law_extremes():
    r = math.prod((1 - (7 - b) / (9 * 65536)) ** 18432 for b in (3, 4))
    g = math.prod((1 - 1 / (9 * (1 << (b + 1)))) ** 18432 for b in (3, 4))
    assert 0.8035 < r < 0.8036 and 2.36e-84 < g < 2.37e-84


def asymmetric():
    """A legal test fixture which never accepts an ambiguous answer."""
    w = specimen()
    w["verdict"] = [0.0, 1.0, -1.0, 0.0, 0.0, -1.0, 3.0]
    return w


def test_incentive_solver_with_literal_claims_and_ties():
    from .incentives import explicit, metrics, optimize

    rng = np.random.default_rng(412)
    weights = [specimen(), asymmetric()]
    for _ in range(10):
        w = specimen()
        w["verdict"] = rng.integers(-1, 2, size=7).astype(float).tolist()
        weights.append(w)
    # Exact sets, one count wrong, or every count included.
    for d in range(5):
        w = specimen()
        w["membership"][d] = 1 if d else -1
        weights.append(w)
    w = specimen()
    w["membership"] = [0] * 5
    weights.append(w)
    agents = [JointPolicy(deployment(block)) for block in weights]
    for n in (2, 6, 12):
        q = rng.integers(0, 2**n, size=(5, 4), dtype=np.uint32)
        q[0] = [0, (1 << n) - 1, 1, 1]  # complements, constants and repeated columns
        for h in range(1, 5):
            scores = optimize(n, q, agents, h)
            first = metrics(scores[:, 0], n)
            assert not first["signed_conflict"].any()
            for key in ("best_positive", "best_signed", "feasible_at_signed"):
                np.testing.assert_array_equal(first[key], first["ideal"])
            for i, columns in enumerate(q):
                table = Table(n, tuple(map(int, columns)))
                for j, reader in enumerate(agents):
                    np.testing.assert_array_equal(
                        scores[i, j], explicit(table, reader, h)
                    )


def test_perverse_incentives_and_threshold():
    from .penalties import attainable, parity, singleton_reader, splitting

    assert singleton_reader(asymmetric())
    assert not singleton_reader(specimen())
    reader = JointPolicy(deployment(asymmetric()))
    for b in (2, 3, 4):
        table = parity(b)
        recorded = attainable(table, b, reader)
        assert all(s == p + i and i >= 2 * p for s, p, i in recorded)
        assert {s for s, p, i in recorded if p >= i} == {0}
        assert {s for s, p, i in recorded if 2 * p == i} >= {0, table.n}
        assert {(s, p) for s, p, i in recorded if 3 * p - i >= table.n // 3} == {
            (table.n, table.n // 3)
        }
    for mass in (2, 4, 8, 61):
        table = splitting(mass)
        for active_only in (False, True):
            values = attainable(table, 2, reader, active_only)
            assert {s for s, p, i in values if p >= i} == {0}
            assert (1 + 2 * mass, 1, 2 * mass) in values
            assert min(i for _, p, i in values if p) == mass


def test_demo_through_the_trusted_simulator():
    from .demo import apparatus, play
    from .on_device import verify_actual

    frame = apparatus("optics", 0)
    n, values = panels("optics")
    raw = panel_archives({"example": policy()}, n, values[:1])
    actual = play(policy(), frame.right, 3, 4)
    verify_actual(actual, raw, (0, 0, 1, 1, 3))
    actual["result"]["unjustified"] = True
    with pytest.raises(ValueError, match="simulator recording"):
        verify_actual(actual, raw, (0, 0, 1, 1, 3))


def test_equivalent_coordinate_map_and_chain_rule():
    torch = pytest.importorskip("torch")
    from .basis_train import basis
    from .policy import Agent

    torch.set_num_threads(1)
    matrix = basis()
    assert torch.linalg.det(matrix).item() == 512
    q = torch.arange(-3, 4, dtype=torch.float64, requires_grad=True)
    policy = Agent(18)
    with torch.no_grad():
        policy.verdict.copy_(matrix @ q)
    predictions = torch.as_tensor(Table(4, (4, 9, 12)).rows(), dtype=q.dtype).expand(
        5, -1, -1
    )
    proposed = torch.arange(4)[None] < torch.arange(5)[:, None]
    actual = policy.reporter(predictions, proposed)
    rows = []
    for s in range(5):
        a, b, c, d, e, f, g = q
        x = 4 / max(1, s) - 3
        count = predictions[0, :s].sum(0)
        z = torch.minimum(count, s - count)
        rows.append(torch.stack([a + b * x, c + d * x, *(e + f * x + g * (8 * z - 4))]))
    expected = torch.stack(rows)
    torch.testing.assert_close(actual, expected)
    expected.square().sum().backward()
    actual.square().sum().backward()
    torch.testing.assert_close(matrix.T @ policy.verdict.grad, q.grad)


@pytest.mark.parametrize("aligned", [False, True])
def test_analytic_update_on_matched_panels(aligned):
    torch = pytest.importorskip("torch")
    from .basis_train import basis
    from .gradients import flatten, replay_batch
    from .policy import Agent, Noise, interact
    from .study import encode, matrix
    from .train import reward

    torch.set_num_threads(1)
    rng = np.random.default_rng(71)
    n, systems = panels("matched")
    table = matrix(systems[:48].reshape(96, 7), n)
    hidden = rng.integers(n, size=48).repeat(2)
    draws = rng.gumbel(size=(4, 96, 7))
    coins = rng.logistic(size=(96, n))
    labels = rng.gumbel(size=(96, 9))
    agent = Agent(71)
    with torch.no_grad():
        agent.membership.copy_(torch.tensor([2.0, -1.5, -1.5, -1.5, -1.5]))
        agent.verdict.copy_(torch.tensor([0.1, 1.4, 0.3, -0.1, -1.1, 0.4, 3.5]))
    state = flatten(agent.weights())
    if aligned:
        state[15:] = np.linalg.solve(basis().numpy(), state[15:])
    predictions = torch.from_numpy(table)
    noise = Noise(*map(torch.from_numpy, (draws, coins, labels)))
    z = interact(agent, predictions, torch.from_numpy(hidden), 4, "count", noise)
    pay = reward(predictions, z.tests, z.readings, z.members, z.choice)
    assert (pay >= 0).any() and (pay < 0).any()
    ((pay + 1) * z.log_probability).mean().backward()
    expected = torch.cat([p.grad.flatten() for p in agent.parameters()])
    if aligned:
        expected[15:] = basis().T @ expected[15:]
    expected *= min(1, 1 / (torch.linalg.vector_norm(expected) + 1e-6))
    raw = dict(
        purchase=(z.tests + 128 * z.readings).numpy()[None],
        masks=encode(z.members.numpy())[None],
        claims=z.choice.numpy()[None],
        reward=pay.numpy()[None],
    )
    args = state, aligned, table, hidden, draws, coins, labels, raw, 0
    actual = replay_batch(*args)
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-12, rtol=0)
    raw["reward"][0, 4] += 1
    with pytest.raises(ValueError, match="reward mismatch"):
        replay_batch(*args)


@pytest.mark.parametrize("b", [3, 4])
def test_refinements_with_equal_optima_and_signed_incentive_gap(b):
    from probefork.realize import realize

    from .paired import expected, histogram, optimal_vectors, pair, plates
    from .penalties import attainable

    member = JointPolicy(deployment(asymmetric()))
    joint = pair(b)
    family = realize(joint, "circuit")
    m = 1 << (b - 1)
    for side in ("left", "right"):
        t = getattr(family, side).compile()
        values = attainable(t, b, member)
        assert values == expected(b, side)
        ordered = optimal_vectors(values)
        assert ordered[0] == (3 * m - 1, -m - 1)
        assert ordered[1] == ((1, 1) if side == "left" else (2 - m, 3 * m - 2))
        assert ordered[2:] == [(3 * m - 1, m - 1), (m, 3 * m - 2)]
    for stripes in (False, True):
        plate = plates(joint, stripes=stripes)["family"]
        assert plate.left.compile() == family.left.compile()
        assert plate.right.compile() == family.right.compile()
    a, c = family.left.compile(), family.right.compile()
    assert all(histogram(a, n) == histogram(c, n) for n in range(1, b))
    assert histogram(a, b) != histogram(c, b)


def test_matched_profiles_even_when_uninformative_purchases_are_forbidden():
    from .paired import optimal_vectors
    from .penalties import attainable
    from .profiles import (
        arms,
        build,
        check_profiles,
        exercise,
        informative_outcomes,
        targets,
        voluntary,
    )

    for k, p, d in ((2, 1, 2), (2, 1, 3), (3, 2, 2), (4, 2, 5), (4, 3, 2)):
        first, second, _ = arms(build(k, p, d))
        wanted = targets(k, p, d)
        r = 1 << p
        if p <= 2:
            count, fixed = check_profiles(first, second, k, None)
            assert count == 2**first.m
            assert max(x["counts"] for x in fixed) == wanted["fixed"]
        for menu, side in ((first, "left"), (second, "right")):
            assert exercise(menu, k, p, "full") == wanted["full"]
            assert exercise(menu, k, p, side) == wanted[side]
            singleton_count = wanted["full"][1]
            optional = (singleton_count, singleton_count, 0)
            assert voluntary(menu, k, p) == optional
            if k == 2:
                agent = JointPolicy(deployment(asymmetric()))
                reachable = attainable(menu, menu.m - 1, agent)
                choices = informative_outcomes(menu)
                early = informative_outcomes(menu, allow_stop=True)
                assert voluntary(menu, k, p, agent) == optional
                assert {x for x in early if x[1] - x[2] >= singleton_count} == {
                    optional
                }
                assert set(choices) <= set(reachable)
                assert optimal_vectors(choices) == optimal_vectors(reachable)
                expected = wanted[side]
                assert optimal_vectors(choices)[1] == (
                    expected[1] - expected[2],
                    expected[0],
                )
                for option in (choices, reachable):
                    best = max(x[1] - x[2] for x in option)
                    assert {x for x in option if x[1] - x[2] == best} == {expected}
        assert wanted["right"][0] - wanted["left"][0] == (d + 1) * (
            (1 << k) - (1 << k) // r
        )


def test_noisy_near_tie_needs_an_exact_equality():
    from .signals import check_tie

    # Empirical first-query collision in the frozen seed 239 stream.
    noise = [0.8296966552734375, 0.8296966552734375, 0.3]
    assert check_tie([10, 10, 9], 16, [1.0, 0.1], noise, 0) == [0, 1]
    with pytest.raises(ValueError, match="near-tie"):
        check_tie([10, 10, 9], 16, [1.0, 0.1], noise, 1)
    with pytest.raises(ValueError, match="near-tie"):
        check_tie([10, 11, 9], 16, [1.0, 0.1], noise, 0)
    noise[1] -= 1e-11
    with pytest.raises(ValueError, match="near-tie"):
        check_tie([10, 10, 9], 16, [1.0, 0.1], noise, 0)


def test_all_entropy_tie_choices_and_certificate():
    from .greedy import certificate, envelope

    values = specimen()
    values["temperatures"] = [-2.0, -3.0]
    values["scales"] = [[1.0, 0.2]] * 4
    model = deployment(values)
    assert certificate(model) == 9
    actor = JointPolicy(model)
    rng = np.random.default_rng(9142)

    def check(t, history, left):
        remaining = t.survivors(history)
        q = t.splitters(remaining)
        if not q:
            return (remaining.bit_count(),) * 3
        if not left:
            return (0, 0, 0)
        score = {
            j: (remaining & t.columns[j]).bit_count()
            * (remaining & ~t.columns[j]).bit_count()
            for j in q
        }
        candidates = [j for j in q if score[j] == max(score.values())]
        answers = []
        for j in candidates:
            a, b = [check(t, (*history, (j, bit)), left - 1) for bit in (0, 1)]
            answers.append(tuple(x + y for x, y in zip(a, b, strict=True)))
        return min(x[0] for x in answers), answers[0][1], max(x[2] for x in answers)

    varied = False
    for _ in range(30):
        t = Table(9, tuple(map(int, rng.integers(512, size=5))))
        solver = envelope(t)
        for budget in range(1, 5):
            lo, first, hi = solver(t.full, budget)
            assert (lo, first, hi) == check(t, (), budget)
            varied |= lo != hi
            actual = sum(row[3] == 1 for row in traverse(t, actor, budget))
            assert lo <= actual <= hi
    assert varied


def test_policy_loader_preserves_every_mode(tmp_path):
    import json

    from .portable import DEPLOYMENTS

    stored = deployment(specimen())
    for folder in set(DEPLOYMENTS.values()):
        out = tmp_path / folder / "deploy"
        out.mkdir(parents=True)
        modes = {k: stored for k, v in DEPLOYMENTS.items() if v == folder}
        (out / "101.json").write_text(json.dumps(modes))
    for mode in DEPLOYMENTS:
        actor = JointPolicy.released(mode=mode, folder=tmp_path)
        assert actor.blind == (mode == "blind")
        assert actor.membership == tuple(stored["params"]["membership"])
    with pytest.raises(ValueError):
        JointPolicy.released(seed=True, folder=tmp_path)


def test_submission_adapter_preserves_probe_and_report():
    from .adapter import SubmitPolicy

    n, systems = panels("optics")
    t = Table(n, tuple(map(int, systems[0, 0])))
    actor = policy()
    adapter = SubmitPolicy(actor)
    records = []
    for truth in range(n):
        seen = ()
        readings = np.full(t.m, -1, np.int8)
        for h in (3, 2, 1, 0):
            public = dict(
                predictions=np.array(t.rows(), np.int8),
                readings=readings.copy(),
                remaining=np.array([h], np.int32),
            )
            move, _ = adapter.predict(public)
            assert move.shape == (n + 2,)
            expected = actor(Observation(t, seen, h))
            if h:
                assert move[0] == expected and not move[1:-1].any() and move[-1] == t.m
                bit = t.read(truth, expected)
                seen += ((expected, bit),)
                readings[expected] = bit
            else:
                assert verify(t, seen, expected, budget=3)
                assert move[0] == t.m + ("identified", "ambiguous", "unresolved").index(expected.verdict)
                assert tuple(np.flatnonzero(move[1:-1])) == expected.candidates
                assert move[-1] == (t.m if expected.separator is None else expected.separator)
            records.append((public, move))
    batch = {k: np.stack([r[k] for r, _ in records]) for k in public}
    out, carried = adapter.predict(batch, state="unused")
    assert carried == "unused"
    np.testing.assert_array_equal(out, np.stack([move for _, move in records]))
    with pytest.raises(ValueError, match="inconsistent"):
        adapter.predict(dict(batch, readings=batch["readings"][:-1]))
    with pytest.raises(ValueError, match="invalid"):
        adapter.predict(dict(public, remaining=np.array([-1])))
    with pytest.raises(ValueError, match="greedy"):
        adapter.predict(public, deterministic=False)


def test_optional_gym_full_action_loop():
    pytest.importorskip("gymnasium")
    from .adapter import SubmitPolicy, rollout
    from .demo import apparatus

    result = rollout(SubmitPolicy(policy()), apparatus("optics", 0).right, 4)
    assert "invalid" not in result
    assert result["total_reward"] == 16 - result.get("unresolved", 0)


def test_published_ambiguity_example():
    """Swap the reader on the exact same public transcripts, both possible truths."""
    from .demo import apparatus, play

    player = {mode: JointPolicy.released(101, mode) for mode in ("count", "basis")}
    panel = apparatus("optics", 2).left
    t = panel.compile()
    assert t.rows()[3] == t.rows()[11]
    for source, actor in player.items():
        actual = play(actor, panel, 3, 3)
        assert actual == play(actor, panel, 11, 3)
        assert actual["result"]["reward"] == (-1 if source == "count" else 1)
        for mode, reader in player.items():
            claim = reader(Observation(t, actual["history"], 0))
            assert claim.candidates == (3, 11)
            assert claim.verdict == ("identified" if mode == "count" else "ambiguous")
            assert verify(t, actual["history"], claim, budget=3) == (mode == "basis")


def test_missing_training_audit_is_not_a_completed_run(tmp_path):
    from .manifest import check_signals

    with pytest.raises(ValueError, match="missing secondary training audit"):
        check_signals(tmp_path, (107,), 8)
    (tmp_path / "sensitivity").mkdir()
    (tmp_path / "sensitivity/signals.csv").write_text("seed,design,group\n")
    with pytest.raises(ValueError, match="missing or shuffled"):
        check_signals(tmp_path, (107,), 8)


def test_entropy_order_certificate_vs_all_test_pairs():
    from .rank import violation, witness

    rng = np.random.default_rng(177)
    state_count = 0
    for n in range(2, 7):
        for h in range(4):
            w = specimen()
            w["temperatures"] = rng.normal(size=2).tolist()
            w["scales"] = rng.normal(size=(4, 2)).tolist()
            player = JointPolicy(deployment(w))
            hist = np.bincount(rng.integers(h + 1, size=n - 2), minlength=h + 1)
            hist[0] += 2
            numbers = tuple(map(int, hist))
            m = n - 1
            buckets = []
            for size in reversed(numbers):
                buckets.append(((1 << size) - 1) << (m + 1 - size))
                m -= size
            buckets = tuple(reversed(buckets))
            options = [
                (
                    value,
                    min(
                        (value & buckets[0]).bit_count(),
                        (buckets[0] & ~value).bit_count(),
                    ),
                )
                for value in range(1 << n)
            ]
            for remaining in range(1, 5 - h):
                actual = violation(player, numbers, remaining)
                expected = any(
                    player.choose(Table(n, (lo, hi)), buckets, 0, remaining) == 0
                    for lo, left in options
                    for hi, right in options
                    if left < right
                )
                assert expected == (actual is not None)
                if actual is not None:
                    witness(player, numbers, remaining, actual)
                state_count += 1
    assert state_count == 50
