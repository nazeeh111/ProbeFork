"""Check the calibration theorem independently against fresh finite experiments."""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

from . import require
from .decision import check_final
from .direct import adaptive, candidates, feedback, fixed_batches, precommit
from .formula import binary_error, channels, encode, layout, one_gain, two
from .inform import experiments, transitions, verify_signal, witnesses

EQUAL = (1, 1)
PRIORS = (EQUAL, (2, 3), (3, 2), (1, 2), (2, 1), (4, 6), (0, 1), (1, 0))
NAMES = ("adaptive", "feedback", "precommitted")
GAPS = {
    3: ((19, 4), 3),
    4: ((97, 51), 6),
    5: ((145, 144), 12),
    6: ((346, 432), 9),
}


def tails(experiment, j):
    """Count positive residues, checking sign symmetry instead of assuming it."""
    table = dict(experiment)
    for (x, y), count in table.items():
        require(table.get((y, x)) == count and abs(x - y) <= 1, "unexpected signal")
    maximum = (1 << (3 - j)) - 1
    return tuple(
        sum(count for ((x, y), count) in experiment if x > y >= lower)
        for lower in range(1, maximum + 1)
    )


def gaps(k, j, risks, trials):
    n, _ = layout(k)
    adaptive_risk, fixed, committed = risks
    require(adaptive_risk <= fixed <= committed, "adaptive class got worse")
    gap = (fixed - adaptive_risk) * n**2
    feedback_gain = (committed - fixed) * n**2
    if j in (1, 2):
        expected, between = GAPS[k] if k < 7 else ((6 * (1 << k) - 29, 4 * (1 << k) - 28), 6)
        require(
            gap == expected[j - 1] and feedback_gain == (between if j == 1 else 0),
            "incorrect two-specimen gap",
        )
        require(
            fixed - adaptive_risk >= Fraction(2, 27) ** (trials - 1) / n,
            "uniform lower bound",
        )
    else:
        require(not gap and not feedback_gain, "unexpected value of adaptation")
    return {
        **{key: str(value) for key, value in zip(NAMES, risks, strict=True)},
        "adaptive_gain_times_N_squared": int(gap),
        "feedback_gain_times_N_squared": int(feedback_gain),
    }


def complete(k):
    a, b = candidates(k)
    n, width = len(a), k + 4
    out = {
        "forecasts_at_threshold": verify_signal(a, b, k),
        "garbling": transitions(a, b, k),
        "diagnosis": check_final(a, b, k),
    }
    summary = {}
    for budget in range(k, width + 1):
        channel, choices = experiments(a, b, k, budget)
        raw = adaptive(a, b, width, budget)
        batches = fixed_batches(a, b, width, budget)
        fixed = feedback(batches, n)
        predicted = feedback([channel], n)
        restricted = feedback(choices, n)
        for weights in PRIORS:
            for r in (1, 2):
                p, q = raw(r, weights), fixed(r, weights)
                require(p == predicted(r, weights), "direct adaptive Bayes risk differs")
                require(q == restricted(r, weights), "direct batch Bayes risk differs")
                require(p <= q, "adaptive versus fixed")
                if budget == width or budget <= k:
                    overlap = Fraction(n - (1 << k), n) if budget == width else 1
                    require(p == overlap**r * Fraction(min(weights), sum(weights)), "endpoint risk")
                if weights == (4, 6):
                    require(p == raw(r, (2, 3)) and q == fixed(r, (2, 3)), "prior rescaling")
        two_trials = raw(2, EQUAL), fixed(2, EQUAL), precommit(batches, n, EQUAL)
        require(
            two_trials[2] == precommit(choices, n, EQUAL), "precommit restriction changed value"
        )
        summary[budget] = {
            "one": str(raw(1, EQUAL)),
            "two": gaps(k, budget - k - 1, two_trials, 2),
            "one_prior_2_3": str(raw(1, (2, 3))),
            "one_fixed_prior_2_3": str(fixed(1, (2, 3))),
            "two_prior_2_3": str(raw(2, (2, 3))),
        }
        print(
            f"Verified raw trees and all batches at k={k}, b={budget}", file=sys.stderr, flush=True
        )
    out["budgets"] = summary
    return out


def check_unequal(k, j, by_trial, across):
    """Exercise both sides of the prior-odds threshold, including the tie."""
    n, _ = layout(k)
    for weights in (*PRIORS, (5, 4), (17, 10), (9, 5), (19, 10), (11, 2)):
        u, v = weights
        lower = Fraction(min(u, v, abs(u - v)), (u + v) * n)
        for r in range(1, 5):
            diff = across(r, weights) - by_trial(r, weights)
            require(diff >= lower * Fraction(2, 27) ** (r - 1), "unequal-prior lower bound")
            if k >= 7:
                require(diff <= Fraction(54 * r, n), "unequal-prior coupling inequality")
                if r == 1:
                    require(diff == one_gain(k, j, weights), "unequal-prior advantage")


def derived(k):
    """Check the exact tail formulas, including their finite exceptions."""
    n, _ = layout(k)
    data = candidates(k) if k <= 9 else None
    if data:
        require(len(data[0]) == n, "population formula")
    out = {}
    for j in range(4):
        if data:
            primary, sets = experiments(*data, k, k + 1 + j)
            best = tails(primary, j)
            options = tuple(tails(ex, j) for ex in sets)
            if k >= 7:
                require((best, options) == channels(k, j), "wrong closed-form tail")
        else:
            best, options = channels(k, j)
            primary, sets = encode(k, best), tuple(encode(k, s) for s in options)
        require(
            encode(k, best) == primary and tuple(encode(k, s) for s in options) == sets,
            "channel differs from its ordered tails",
        )
        by_trial, across = feedback((primary,), n), feedback(sets, n)
        risks = by_trial(2, EQUAL), across(2, EQUAL), precommit(sets, n, EQUAL)
        require(two(k, best, options) == risks, "ordered-tail formula")
        require(by_trial(1, EQUAL) == Fraction(n - (1 << k), 2 * n), "wrong one-trial risk")
        if j in (1, 2):
            check_unequal(k, j, by_trial, across)
            for r in (2, 3, 4):
                diff = across(r, EQUAL) - by_trial(r, EQUAL)
                require(diff >= Fraction(2, 27) ** (r - 1) / n, "missed strict inequality")
                if k >= 7:
                    require(diff <= Fraction(54 * r, n), "coupling inequality")
        if j == 2:
            for weights in PRIORS:
                for r in range(5):
                    require(
                        by_trial(r, weights) == binary_error(k, r, best[0], weights)
                        and across(r, weights)
                        == binary_error(k, r, min(x[0] for x in options), weights),
                        "binary-residue formula",
                    )
        out[j] = gaps(k, j, risks, 2)
    results = {"N": n, "risks_at_two_trials": out}
    if data:
        results["strict_seed_examples"] = witnesses(*data, k)
    return results


def audit():
    return {
        "prior_weights": PRIORS,
        "exhaustive": {k: complete(k) for k in (3, 4)},
        "ordered_tails": {k: derived(k) for k in (3, 4, 5, 6, 7, 8, 9, 17, 18, 40)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print", action="store_true", dest="emit", help="emit recomputed evidence"
    )
    args = parser.parse_args()
    data = json.dumps(audit(), sort_keys=True, indent=2) + "\n"
    if args.emit:
        print(data, end="")
    else:
        require(data == Path(__file__).with_name("verified.json").read_text(), "evidence differs")
        print("Verified the calibration error and diagnostic decision checks.")
