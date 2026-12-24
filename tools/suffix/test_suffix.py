"""Finite and adversarial controls for the last-purchase boundary study."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, pairwise
from pathlib import Path

import pytest

from probefork import Oracle, Table

from . import control, examples, model

PATH = Path(__file__).resolve().parent / "evidence"


@pytest.mark.parametrize("n", range(2, 10))
def test_order_under_arbitrary_positive_class_masses(n):
    # Every ordered composition and every distinct induced class partition.
    for k in range(2, n + 1):
        for cuts in combinations(range(1, n), k - 1):
            masses = tuple(y - x for x, y in zip((0, *cuts), (*cuts, n), strict=True))
            by_gain, two = defaultdict(list), defaultdict(list)
            for chosen in range(1, 1 << (k - 1)):
                size = sum(v for i, v in enumerate(masses) if (chosen >> i) & 1)
                left = chosen.bit_count()
                gain = size * (left == 1) + (n - size) * (k - left == 1)
                by_gain[gain].append(control.priority(n, min(size, n - size), left, k - left))
                smaller, larger = sorted(((size, left), (n - size, k - left)))
                big_k = larger[1]
                t = Fraction(3, 2) if big_k == 1 else Fraction(big_k, big_k + 1)
                two[gain].append(Fraction(smaller[0], n) + 276 * t)
            for values in (by_gain, two):
                for less, more in pairwise(sorted(values)):
                    assert min(values[more]) - max(values[less]) >= Fraction(1, n)


@pytest.mark.parametrize("n", [4, 5, 8, 17, 24, 100])
def test_coefficient_threshold_is_a_real_decision_tie(n):
    # Two index bits, plus one test that isolates the first of four classes.
    weights = (1, n // 2 - 1, 1, n - n // 2 - 1)
    words = tuple(w for w, c in zip((4, 1, 2, 3), weights, strict=True) for _ in range(c))
    table = Table(n, tuple(sum(((w >> j) & 1) << i for i, w in enumerate(words)) for j in range(3)))
    assert [examples.gain(table, table.full, j) for j in range(3)] == [0, 0, 1]
    split = Fraction(12 * (n // 2 - 1), n)
    assert control.priority(n, 1, 1, 3, coefficient=split) == control.priority(
        n, n // 2, 2, 2, coefficient=split
    )
    assert control.priority(n, 1, 1, 3) > control.priority(n, n // 2, 2, 2)


def test_reduction_on_three_cube():
    # The representative signatures preserve every observed gain and descriptor.
    exact = set()
    for mask in range(1, 256):
        words = tuple(i for i in range(8) if (mask >> i) & 1)
        exact.update(signature for _, signature in model.decisive((words,)))
    reduced = set()
    for size in (4, 5):
        reduced.update(sig for _, sig in model.decisive(model.anchored(3, size)))
    assert exact == reduced and len(exact) == 3


def test_duplicate_words_change_the_reward():
    cases = list(model.actions((0, 1, 2, 2, 2)))
    assert [g for j, g, key in cases] == [1, 3]
    assert [g for j, g, key in model.actions((0, 1, 2))] == [1, 1]
    # Collapsing the aliases before computing the target changes the decision.
    assert len(list(model.decisive([(0, 1, 2, 2, 2), (0, 1, 2)]))) == 1


def test_fixed_prefix_is_sufficient_and_critically_hard():
    t = examples.challenge()
    planner = Oracle(t)
    assert planner.value(3).solved == 9 and planner.fixed(3)[0] == 7
    opts = [max(examples.gain(t, s, j) for j in t.splitters(s)) for s in examples.branches(t)]
    assert opts == [2, 3, 2, 2]
    with (PATH / "handoff.csv").open(encoding="utf8") as stream:
        rows = [r for r in csv.DictReader(stream) if not r["policy"].startswith("smol_init:")]
    assert len(rows) == 60 and max(int(r["forced_upper"]) for r in rows) == 8
    assert max(float(r["worst_gap"]) for r in rows) < -0.39
    assert Counter(int(r["optimistic"]) for r in rows) == {8: 49, 9: 11}


def test_realizations_and_padding_unchanged():
    outcome = examples.examples()
    assert outcome["handoff"]["circuit"] == outcome["handoff"]["optics"]
    t = examples.padding()
    for m in (6, 7, 8):
        table = Table(16, t.columns[:m])
        assert len(table.blocks) == 16
        s = table.survivors(((3, 0), (4, 0), (5, 0)))
        assert s == 31 and [examples.gain(table, s, j) for j in table.splitters(s)] == [0, 0, 1]
    with (PATH / "padding.csv").open(encoding="utf8") as stream:
        selected = [r for r in csv.DictReader(stream) if r["policy"] == "grid:179"]
    assert [int(r["gain"]) for r in selected] == [1, 0, 1]


def test_a_repaired_trial_has_the_same_early_record():
    with (PATH / "traces.csv").open(encoding="utf8") as stream:
        rows = [
            r for r in csv.DictReader(stream) if r["cohort"] == "optics" and r["policy"] == "smol"
        ]
    for row in rows:
        add = int(row["repeated_lost_rows"]) + int(row["distinct_lost_rows"])
        assert int(row["repaired"]) == int(row["certified"]) + add
        assert int(row["early"]) <= int(row["certified"]) <= int(row["trials"])
    assert sum(int(row["repaired"]) for row in rows) == 174831


def test_missing_split_key_and_zero_margin_are_rejected():
    np = pytest.importorskip("numpy", minversion="2")
    from . import bounds

    index = np.full((2, 1, 2, 5), -1, dtype=np.int32)
    ones = np.ones((len(bounds.MODELS), 2), dtype=np.float32)
    index[:, 0, 0, 0] = 0
    with pytest.raises(ValueError, match="genuine choice"):
        bounds.gaps(index, ones)
    index[:, 0, 1, 0] = 1
    measured = bounds.gaps(index, ones)
    assert not (measured > 0).any()


def test_replay_every_earlier_policy_choice():
    pytest.importorskip("numpy", minversion="2")
    from . import handoff

    assert handoff.challenge_scores(PATH)["trained_max_forced"] == 8
    gaps = handoff.dormant(PATH)["padding_gap_grid179"]
    assert gaps[0] > 0 > gaps[1] and gaps[2] > 0


def test_weighted_tie_breakpoint_and_one_unavoidable_tie():
    pytest.importorskip("numpy", minversion="2")
    from .frontier import FIELDS, score

    def replay(words):
        values = score(words, [[0] for _ in words])
        return dict(zip(FIELDS, values, strict=True))

    # One of the three clean classes contains three indistinguishable rows.
    out = replay([0, 1, 2, 2, 2])
    assert (out["before_id"], out["before_tie"]) == (1, 0)
    assert (out["after_id"], out["after_tie"]) == (0, 3)
    assert out["gain_repeated"] == 2 and out["h3"] == 1
    for credit in (Fraction(0), Fraction(1, 3), Fraction(7, 10), Fraction(1)):
        envelope = out["after_id"] + credit * out["after_tie"]
        envelope += out["h3"] * max(0, 1 - credit * 3)
        assert envelope == max(1, credit * 3)

    # With two classes there is no tradeoff. Both outcomes obtain a certificate.
    out = replay([0, 1, 1, 1])
    assert out["after_id"] == 1 and out["after_tie"] == 3
    assert not any(value for k, value in out.items() if k.startswith("h"))


def test_frontier_rejects_leaked_actions_and_unearned_stops():
    pytest.importorskip("numpy", minversion="2")
    from .frontier import score

    with pytest.raises(ValueError, match="hidden-dependent"):
        score([0, 1, 2], [[0], [1], [0]])
    with pytest.raises(ValueError, match="early stop"):
        score([0, 1, 2], [[-1]] * 3)
    with pytest.raises(ValueError, match="after stopping"):
        score([0, 1], [[0, -1, 0], [0, -1, -1]])


def binary_table(words):
    return Table(
        len(words),
        tuple(
            sum(((x >> j) & 1) << i for i, x in enumerate(words))
            for j in range(max(words).bit_length())
        ),
    )


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ((0, 1, 2, 2, 2), (1, 0, 0)),
        ((0, 1, 1, 2, 2, 2), (1, 1, 0)),
        ((0, 1, 2, 3, 4), (2, 2, 2)),
    ],
)
def test_retained_certificates(words, expected):
    t = binary_table(words)
    chosen = tuple(
        control.choose_final(t, t.full, incumbent=0, preserve=kind)
        for kind in ("none", "ids", "all")
    )
    assert chosen == expected
    assert control.choose_final(t, t.blocks[0]) is None
    with pytest.raises(ValueError, match="splitting incumbent"):
        control.choose_final(t, t.full, preserve="all", incumbent=True)
    pytest.importorskip("numpy", minversion="2")
    from .frontier import FIELDS, score

    counts = dict(zip(FIELDS, score(words, [[0]] * len(words), public=t), strict=True))
    for expected_j, label in zip(expected, ("after", "keep_ids", "keep_all"), strict=True):
        assert counts[label + "_id"] + counts[label + "_tie"] == examples.gain(
            t, t.full, expected_j
        )


def test_incomplete_clean_class_is_rejected():
    t = binary_table((0, 1, 1))
    with pytest.raises(ValueError, match="complete classes"):
        control.choose_final(t, 3)


def test_labels_matched_through_the_budget_and_direct_differences():
    pytest.importorskip("numpy", minversion="2")
    from .twins import audit

    result = audit(PATH)
    assert set(result) == {"three", "three_clone", "four_clone"}
    for name, report in result.items():
        assert len(report["first"]) == (5 if name == "four_clone" else 4)
        assert sum(report["prefix_values"]) == report["adaptive"]
        assert report["left_gap"] > 0 > report["right_gap"]
        assert report["left_direct"] == report["right_direct"]
        direct = report["direct_example"]
        assert direct["left_direct"] != direct["right_direct"]


def test_match_rejects_one_changed_reading():
    pytest.importorskip("numpy", minversion="2")
    from .twins import CASES, compare, family

    joint = family(CASES[0])
    a = Table(joint.n, joint.columns[:-2])
    b = Table(joint.n, (*joint.columns[:-3], joint.columns[-2] ^ 1))
    with pytest.raises(ValueError, match="profile difference"):
        compare(a, b, CASES[0])


def test_one_supplied_coordinate_cannot_guarantee_optimality():
    first, second = control.minimum()
    assert first["changed_coordinates"] == [0, 1, 8, 9, 11, 15, 29]
    assert set(second["changed_coordinates"]).isdisjoint(first["changed_coordinates"])
    for case in (first, second):
        base = Table(16, case["columns"])
        live = base.survivors(((4, 0), (5, 0), (6, 0)))
        assert live == base.survivors(((5, 0), (6, 0)))
        assert live.bit_count() == 10
        assert control.choose_final(base, live) == case["optimal_before"]
        for device in ("circuit", "optics"):
            assert examples.physical(base, device).compile() == base


def test_tight_two_coordinate_margin_and_threshold():
    words = [0] * 8 + list(range(1, 16)) + [31]
    t = binary_table([w | (int(w < 2) << 5) for w in words])
    assert len(t.blocks) == 17 and t.n == 24
    assert [examples.gain(t, t.full, j) for j in range(6)] == [0, 0, 0, 0, 1, 0]

    def score(j, multiplier):
        pos = t.columns[j]
        sides = (pos, t.full ^ pos)
        (a, _), (_, k) = sorted((s.bit_count(), sum(bool(b & s) for b in t.blocks)) for s in sides)
        return Fraction(a, t.n) + multiplier * Fraction(k, k + 1)

    for delta, c in ((0, Fraction(272, 3)), (1, 102)):
        bounds = [
            Fraction(k * (k - r + 1) * (n - k + r - 1 + delta), n * (r - 1))
            for n in range(4, 25)
            for k in range(4, n + 1)
            for r in range(2, k - 1)
        ]
        assert max(bounds) == c
        assert score(4, c) - score(5, c) == Fraction(delta, 24)
        assert score(4, c) == max(score(j, c) for j in range(t.m))


def test_smallest_irrelevant_change_and_ties():
    from . import null

    a, b = null.arms(null.joint(3))
    assert a.m == b.m == 5 and a.n == b.n == 12
    assert null.compare(a, b, 3) == 4
    for arm, scores, counts, final in [
        (a, (19, 22, 22, 0, 19), (5, 6, 6, 2, 5), 6),
        (b, (25, 22, 22, 0, 25), (4, 6, 6, 2, 4), 4),
    ]:
        record = null.policy(arm, 3)
        assert record["count"] == final
        for (v, lo, hi), x, y in zip(record["seed_actions"], scores, counts, strict=True):
            assert 60 * Fraction(v) == x and lo == hi == y
        assert Oracle(arm).value(3).solved == 6
    with pytest.raises(ValueError, match="matching order"):
        null.compare(a, a, 3)


def test_smallest_irrelevant_change_in_trained_grid():
    pytest.importorskip("numpy", minversion="2")
    from .null import numerical

    entry = numerical(PATH)["b4"]
    assert (entry["n"], entry["m"]) == (20, 6)
    assert entry["witness"]["policy"] == "grid:239"
    assert entry["witness"]["left_min"] > entry["witness"]["right_max"]
