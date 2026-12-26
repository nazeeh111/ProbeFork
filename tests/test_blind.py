"""Public-history control, alias multiplicities and the three-slice design."""

from dataclasses import replace
from fractions import Fraction
from itertools import combinations_with_replacement

import pytest

from probefork import (
    BlindEpisode, DisclosureDesign, FeedbackOracle, Table, alias_pair, blind_action, verify,
)
from probefork.feedback import VIEWS


def replay(a, b, h, view):
    oracle = FeedbackOracle(a, b, classes=True)
    played = {}
    wins = spent = 0
    for arm, actual in enumerate((a, b)):
        for row in range(a.n):
            episode = BlindEpisode(a, b, arm, row, h, view=view)
            while True:
                state = episode.observe()
                choice = blind_action(state, oracle)
                assert played.setdefault(state, choice) == choice
                assert state.view == view and state.possible[arm]
                if choice is not None:
                    assert choice in state.available
                last = episode.step(choice)
                if last is not None:
                    report, result = last
                    break
            final = episode.observe()
            assert final.live[arm] == actual.survivors(final.history)
            assert verify(actual, final.history, report, budget=h)
            assert result.valid and not result.unjustified and row in report.candidates
            assert result.reward == int(report.verdict != "unresolved")
            wins += result.reward
            spent += result.spent
    target = oracle.value(h, view)
    assert (wins, spent) == (target.solved, -target.neg_cost)
    return wins, spent


@pytest.mark.parametrize("k,w", [(1, 1), (1, 7), (2, 2), (3, 4)])
def test_credit_for_the_entire_irreducible_class(k, w):
    a, b = alias_pair(k, w)
    n = (w + 3) << k
    assert a.n == b.n == n and a.blocks == b.blocks
    for view in VIEWS:
        value = replay(a, b, k+1, view)
        if view in ("raw", "mask"):
            assert value == (w << k, ((k+2)*w + 8) << k)
        else:
            assert value == (w << (k+1), 2*n*(k+1))


def test_messages_survive_until_stop_even_when_current_signals_agree():
    # Only B splits on column 2 initially. After observing 0 on column 0
    # both models predict the same last columns, so forgetting would matter.
    a, b = Table(4, (12, 10, 0)), Table(4, (12, 10, 8))
    for view in ("mask", "counts"):
        left, right = (BlindEpisode(a, b, arm, 1, 3, view=view) for arm in (0, 1))
        assert left.observe().messages != right.observe().messages
        assert left.step(0) is None and right.step(0) is None
        s, t = left.observe(), right.observe()
        assert s.available == t.available == (1, 2)
        assert s.history == t.history and s.messages[-1] == t.messages[-1]
        assert s.live == (3, 0) and t.live == (0, 3)
        for bad in (s.messages[:-1], s.messages[::-1], (*s.messages, ()), ((True,), s.messages[1])):
            with pytest.raises(ValueError):
                blind_action(replace(s, messages=bad))
        assert left.step(None)[1].reward == 0
        with pytest.raises(RuntimeError):
            left.step(1)
        with pytest.raises(ValueError):
            right.step(0)
    raw = BlindEpisode(a, b, 1, 3, 2)
    assert raw.observe().possible == (True, True)
    raw.step(2)
    assert raw.observe().possible == (False, True)
    with pytest.raises(ValueError):
        blind_action(raw.observe(), FeedbackOracle(b, a, classes=True))


def test_all_small_thresholds_and_a_guarded_mixture():
    for b, d in combinations_with_replacement(range(-1, 3), 2):
        design = DisclosureDesign(3, b, d, False)
        oracle = FeedbackOracle(*design.tables())
        assert design.successes == {v: oracle.value(design.budget, v).solved for v in VIEWS}
    design = DisclosureDesign()
    a, b = design.tables()
    assert (a.n, a.m) == (b.n, b.m) == (1906, 13)
    assert a.columns[:-1] == b.columns[:-1] and a.columns[-1] != b.columns[-1]
    assert design.successes == dict(raw=732, mask=788, counts=1170, known=1170)
    assert design.gains == (Fraction(14, 953), Fraction(191, 1906))
    for w in (1, 2, 6):
        a, b = alias_pair(4, w, guarded=True)
        assert a.blocks == b.blocks and a.n == b.n == 16*(w+3)+8
        assert (a.columns[-1] ^ b.columns[-1]).bit_count() == a.n - 8
        oracle = FeedbackOracle(a, b, classes=True)
        assert oracle.value(5, "mask") == oracle.value(5, "raw")


def test_choose_effect_sizes_without_exposing_the_matrices():
    target = DisclosureDesign.nearest(34, "1/5", "0.05")
    assert target == DisclosureDesign(34, 15, 22)
    assert target.n == 46571042748
    with pytest.raises(ValueError):
        target.tables()
    for x, y in (("0", "1/4"), (0.1, 0), (-1, 0), (1, -1)):
        with pytest.raises(ValueError):
            DisclosureDesign.nearest(10, x, y)
    for args in ((5, 3, 4), (3, -2, 2, False), (7, 6, 5), (8, 6, 8)):
        with pytest.raises(ValueError):
            DisclosureDesign(*args)
    for args in ((True, 4), (1, False), (4, 0), (2000, 1)):
        with pytest.raises(ValueError):
            alias_pair(*args)
    with pytest.raises(ValueError):
        alias_pair(3, 4, guarded=True)


@pytest.mark.parametrize("device", ["grating", "circuit"])
def test_real_measurements_on_a_shared_device(device):
    design = DisclosureDesign(4, 1, 3, False)
    assert design.gains == (Fraction(1, 12), Fraction(1, 24))
    left, right = design.panels(device)
    a, b = design.tables()
    assert (left.compile(), right.compile()) == (a, b)
    for arm, view in enumerate(("mask", "counts")):
        env = BlindEpisode(left, right, arm, 11, design.budget, view=view)
        policy = FeedbackOracle(a, b)
        while not (last := env.step(blind_action(env.observe(), policy))):
            assert env.observe().possible[arm]
        report, score = last
        assert score.valid and 11 in report.candidates


@pytest.mark.parametrize("d", [DisclosureDesign(3, 0, 1, False), DisclosureDesign(4, 1, 3, False)])
def test_symbolic_mixture_is_exact_at_every_history(d):
    from itertools import product

    from probefork import FeedbackEpisode, feedback_action, feedback_value

    meters = [d.instrument(arm) for arm in ("left", "right")]
    words = d.tables()
    for meter, table in zip(meters, words, strict=True):
        assert set(table.rows()) == set(meter.explicit().rows())
        for choices in product((-1, 0, 1), repeat=d.width):
            path = tuple((i, y) for i, y in enumerate(choices) if y >= 0)
            live = table.full
            for i, y in path:
                live &= table.columns[i] if y else ~table.columns[i]
            assert meter.count(path) == live.bit_count()
    for view in VIEWS:
        spent = won = 0
        for meter in meters:
            for row in range(meter.n):
                episode = FeedbackEpisode(meter, meter.unrank(row), view=view)
                while (out := episode.step(feedback_action(episode.observe()))) is None:
                    pass
                proof, grade = out
                assert grade.valid and meter.verify(episode.observe().history, proof, budget=d.budget)
                won += grade.reward
                spent += grade.spent
        solution = feedback_value(d.order, view, family=d, guarded=d.guarded)
        assert (won, spent) == (solution.solved, -solution.neg_cost)
        assert won == d.successes[view]


def test_mixture_partition_and_real_high_order_guard():
    from probefork import FeedbackEpisode, ForecastInstrument, feedback_action

    design = DisclosureDesign.nearest(18, "0.2", "0.05")
    with pytest.raises(ValueError):
        ForecastInstrument(6, "right", True, design)
    actual = design.instrument("right")
    for q in (0, 1, 4, 8, len(design.prefix)):
        prefix = tuple((j, int(i < q)) for i, j in enumerate(design.prefix))
        assert actual.count(prefix) == design.residual(q).n
    # A genuine guard row and a core row that excludes every guard early.
    for name in (8 << (design.order-1), actual.sample(34, ((5, 1),))):
        assert actual.contains(name)
        trial = FeedbackEpisode(actual, name, view="mask", grating=True)
        first = trial.observe()
        with pytest.raises(ValueError):
            feedback_action(replace(first, informative=()))
        while (out := trial.step(feedback_action(trial.observe()))) is None:
            pass
        proof, grade = out
        assert grade.valid and actual.verify(trial.observe().history, proof, budget=design.budget)
