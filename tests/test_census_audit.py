"""Small adversarial controls for the independent five-test census checker."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from random import Random

import pytest

from tools import check_census as audit


def test_full_inputs_can_hide_the_choice():
    a, b = 6756122, 5969702
    x, y = audit.optimum(a), audit.optimum(b)
    assert x == (5, 6, 5, 4, 5)
    assert y == (5, 5, 6, 4, 5)
    full = audit.openings(12, a)
    assert full == audit.openings(12, b)
    assert full[1] == full[2]
    result = {}
    ceiling = audit.opening_bounds([(12, 64, a, b, x, y)], result)
    assert ceiling["oracle_fraction"] == "1/2"
    assert ceiling["shared_fraction"] == ceiling["full_fraction"] == result["full"] == "11/24"


def test_feature_order_irrelevant_under_column_permutation_and_complement():
    labels = audit.openings(14, 108162472)
    for order in audit.ORDERS:

        def change(word, order=order):
            return sum(((word >> j) & 1) << i for i, j in enumerate(order)) ^ 0b10101

        support = sum(1 << change(w) for w in audit.bits(108162472))
        assert audit.openings(14, support) == tuple(labels[j] for j in order)


def test_two_menus_force_opposite_pointwise_orders():
    a, b = 108162472, 108193162
    u, v = audit.openings(14, a), audit.openings(14, b)
    assert (u[0], u[4]) == (v[0], v[4])
    assert u[0] != u[4]
    assert audit.optimum(a) == (4, 4, 4, 4, 5)
    assert audit.optimum(b) == (5, 4, 4, 4, 4)
    scores = {keys: dict(zip(keys, audit.optimum(s), strict=True)) for keys, s in ((u, a), (v, b))}
    assert audit.pointwise_cost(scores) == 1


def test_uniform_priority_can_reward_deliberate_ties():
    # A strict priority loses one. A tie loses only 1/4 per menu.
    lookup = {(0, 0, 0, 1): {0: 1, 1: 0}, (0, 1, 1, 1): {0: 0, 1: 1}}
    assert audit.pointwise_cost(lookup) == Fraction(1, 2)


@pytest.mark.parametrize("seed", range(8))
def test_scalar_ceiling_matches_all_weak_orders(seed):
    rng = Random(seed)
    lookup = {}
    for _ in range(7):
        menu = tuple(sorted(rng.choices(range(4), k=5)))
        lookup[menu] = {z: rng.randrange(5) for z in menu}

    def exact(order):
        gap = 0
        for menu, score in lookup.items():
            highest = max(order[z] for z in menu)
            winners = [score[z] for z in menu if order[z] == highest]
            gap += max(score.values()) - Fraction(sum(winners), len(winners))
        return gap

    assert audit.pointwise_cost(lookup) == min(map(exact, product(range(4), repeat=4)))


def test_both_choices_keep_one_global_priority_at_every_node():
    np = pytest.importorskip("numpy", minversion="2.0")
    lower = np.zeros((4, 120, 2), dtype=np.uint8)
    lower[1] = 1
    lower[2, :, 0] = [2 * (p.index(1) < p.index(4)) for p in audit.ORDERS]
    lower[2, :, 1] = 2
    lower[3] = 2
    cuts = ((2, 1), (1, 1), (3, 1), (2, 2), (0, 0))
    balance = [3, 4, 3, 1, 0]
    row = np.array([[0b01011, *balance, *(x for cut in cuts for x in cut)]])
    actions = audit.decisions(row, lower)[0]
    for t, order in enumerate(audit.ORDERS):

        def value(j, k, t=t):
            return sum(int(lower[x, t, k]) for x in cuts[j])

        base = next(j for j in order if j in (0, 1, 3))
        plan = max((j for j in order if balance[j]), key=lambda j: (value(j, 0), balance[j]))
        assert actions[t].tolist() == [base, value(base, 0), plan, value(plan, 1)]


@pytest.fixture(scope="module")
def release():
    pytest.importorskip("numpy", minversion="2.0")
    folder = audit.RESULTS / "census"
    keys, logits = audit.score_archive(folder, False)
    data = audit.read_graph(folder, 12, audit.read_population(folder))
    levels = audit.inspect_graph(12, data, keys, logits, {})
    return keys, logits, data, levels


@pytest.mark.parametrize(
    ("field", "index", "reason"),
    [
        ("features", (0, 0, 0), "feature"),
        ("last", (0, 0), "immediate"),
        ("ties", (0, 0), "maximizers"),
        ("nodes", (0, 0), "stopping"),
        ("nodes", (0, 1), "balance"),
        ("nodes", (0, 2), "branch"),
    ],
)
def test_tampered_graph_fails(release, field, index, reason):
    keys, logits, data, _ = release
    bad = data[field].copy()
    bad[index] = 0 if reason == "branch" else -1 if reason == "feature" else bad[index] + 1
    with pytest.raises(ValueError, match=reason):
        audit.inspect_graph(12, {**data, field: bad}, keys, logits, {})


def test_switching_two_priority_columns_keeps_means_but_fails_replay(release):
    _, _, data, levels = release
    audit.check_decisions(levels, data)
    wrong = data["events"][:, :, ::-1]
    assert (wrong != data["events"]).any()
    with pytest.raises(ValueError, match="priority replay"):
        audit.check_decisions(levels, {**data, "events": wrong})


def test_an_equal_logit_can_hide_a_last_step_error(release):
    np = pytest.importorskip("numpy", minversion="2.0")
    _, _, data, _ = release
    opportunities, errors = audit.last_purchase_errors(data)
    assert opportunities > 0
    assert errors[audit.POLICIES.index("last")] == 0
    assert errors[audit.POLICIES.index("entropy")] == opportunities
    # Add an inferior action to one last-step argmax tie without replacing
    # the existing optimal choice. Some column priority now fails.
    ties = data["ties"].copy()
    ties[1] = ties[1] | ties[0]
    _, perturbed = audit.last_purchase_errors({**data, "ties": ties})
    assert perturbed[1] == opportunities
    assert np.array_equal(errors[2:], perturbed[2:])


def test_changed_pair_weight_affects_opening_bounds():
    records = audit.read_population(audit.RESULTS / "census")
    few = [x for x in records if x[0] == 12]
    before = audit.opening_bounds(few)
    assert before["full_fraction"] == "22/45"
    n, w, *rest = next(x for x in few if audit.openings(12, x[2]) == audit.openings(12, x[3]))
    after = audit.opening_bounds([*few, (n, w, *rest)])
    assert after["full_fraction"] != before["full_fraction"]


def test_all_weak_orders_on_equal_choices():
    # Simultaneous coalescing of unrelated ties cannot reduce the attainable value.
    assert audit.pointwise_cost({(0, 1, 2): {0: 7, 1: 7, 2: 7}}) == 0


def test_fresh_row_trajectories_under_literal_relabeling(release):
    """Permute the tests and complement columns. Simulate each truth separately."""
    from functools import cache

    keys, logits, data, _ = release
    for arm, s in enumerate(data["support"][0].tolist()):
        for t in (0, 9, 67, 93, 119):
            order = audit.ORDERS[t]
            words = tuple(
                sum(((w >> j) & 1) << i for i, j in enumerate(order)) ^ 0b10101
                for w in reversed(list(audit.bits(s)))
            )
            for label in ("smol:101", "smol_summary:127", "smol_init:113", "grid:151"):
                model = audit.POLICIES.index(label)
                limited = label.startswith("smol_summary:")
                scores = logits[model - 2]

                @cache
                def choose(survivors, h, rollout, scores=scores, limited=limited, words=words):
                    choices = {}
                    for j in range(5):
                        low = tuple(w for w in survivors if not w >> j & 1)
                        high = tuple(w for w in survivors if w >> j & 1)
                        if not low or not high:
                            continue
                        if rollout:
                            top = sum(
                                trace(w, part, h - 1, False)[1]
                                for part in (low, high)
                                for w in part
                            )
                            choices[j] = (top, min(len(low), len(high)))
                        else:
                            a, b = (sum(1 << w for w in part) for part in (low, high))
                            raw = audit.encoded(audit.action_key(len(words), h, a, b, limited))
                            choices[j] = scores[keys[raw]]
                    return max(choices, key=choices.get)

                def trace(truth, survivors, h, rollout):
                    first = None
                    while len(survivors) > 1 and h:
                        test = choose(survivors, h, rollout)
                        if first is None:
                            first = test
                        survivors = tuple(w for w in survivors if not ((truth ^ w) >> test) & 1)
                        h -= 1
                    return first, len(survivors) == 1

                for rolled in (False, True):
                    results = [trace(w, words, 3, rolled) for w in words]
                    root, count = data["events"][model, arm, t, 2 * rolled : 2 * rolled + 2]
                    assert {order[i] for i, _ in results} == {int(root)}
                    assert sum(won for _, won in results) == count


def test_three_cube_certificate_rejects_one_bad_score_and_missing_vector(release):
    keys, logits, _, _ = release
    result = audit.suffix_certificate(keys, logits)
    assert result["trained_certified"] == 60
    assert result["initializations_certified"] == [127, 191, 223]
    assert result["five_bit_supports"] == 1995537270
    assert Fraction(result["least_trained_logit_gap"]) > 0

    # A star on the three-cube with an extra unit diagonal. Two of its
    # splits lose all singletons, while choosing the third certifies one.
    support = sum(1 << w for w in (0, 1, 2, 3, 4))
    c = audit.COLUMNS[0]
    raw = audit.encoded(audit.action_key(12, 1, support & c, support & ~c))
    adversarial = logits.copy()
    adversarial[0, keys[raw]] = 1 + logits.max()
    with pytest.raises(ValueError, match="last-step error"):
        audit.suffix_certificate(keys, adversarial)
    partial = keys.copy()
    del partial[raw]
    with pytest.raises(ValueError, match="absent last-purchase"):
        audit.suffix_certificate(partial, logits)
