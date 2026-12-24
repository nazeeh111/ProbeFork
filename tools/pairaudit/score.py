"""Exact score-function calculation for the four credit assignments.

For each of three rows on two instruments, use an independent Bernoulli
choice with specified probability and derivative in a shared parameter.
The choice is the reward. A fixed baseline is subtracted in every episode.
This tests acquisition gradients before the common local entropy bonus.
"""

from __future__ import annotations

import json
from fractions import Fraction as Q
from itertools import permutations, product
from math import prod


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mean(entries):
    return sum(entries, Q(0)) / len(entries)


def check_case(left, right, left_derivative, right_derivative):
    size = len(left)
    basis = tuple(range(size))
    shuffles = tuple(permutations(basis))
    probabilities = left + right
    derivatives = left_derivative + right_derivative
    rule = ("own", "aligned", "shuffled", "averaged")
    estimates = {name: Q(0) for name in rule}
    baseline = Q(7, 16)
    total = 0
    for pattern in product((0, 1), repeat=2 * size):
        chance = prod(p if x else 1 - p for x, p in zip(pattern, probabilities, strict=True))
        total += chance
        scores = [
            d / p if x else -d / (1 - p)
            for x, p, d in zip(pattern, probabilities, derivatives, strict=True)
        ]
        a, b = pattern[:size], pattern[size:]

        def assign(order, a=a, b=b):
            out = [0] * (2 * size)
            for i, j in enumerate(order):
                out[i] = out[size + j] = a[i] * b[j]
            return out

        averaged = [x * mean(b) for x in a] + [x * mean(a) for x in b]
        credits = list(map(assign, shuffles))
        exact = [mean(column) for column in zip(*credits, strict=True)]
        require(averaged == exact, "conditional permutation mean")
        vectors = (pattern, assign(basis), exact, averaged)
        for name, values in zip(rule, vectors, strict=True):
            estimates[name] += chance * mean(
                [s * (v - baseline) for s, v in zip(scores, values, strict=True)]
            )
    require(total == 1, "path probabilities")
    own = mean(derivatives)
    aligned = mean([left_derivative[i] * right[i] + left[i] * right_derivative[i] for i in basis])
    independent = mean(left_derivative) * mean(right) + mean(left) * mean(right_derivative)
    expected = {
        "own": own,
        "aligned": aligned / 2,
        "shuffled": independent / 2,
        "averaged": independent / 2,
    }
    require(estimates == expected, "score-function normalization")
    return {
        "marginal_derivative": str(own),
        "joint_derivative": str(aligned),
        "independent_truth_derivative": str(independent),
        "expected_ascent": {k: str(v) for k, v in estimates.items()},
    }


def check():
    p = [Q(x, 4) for x in (1, 2, 3)]
    v = [Q(x, 8) for x in (-1, 0, 1)]
    positive = check_case(p, p, v, v)
    negative = check_case(p, p[::-1], v, v[::-1])
    shifted = check_case(p, p[::-1], [Q(1, 8)] * 3, v)
    require(
        positive["joint_derivative"] == "1/24" and negative["joint_derivative"] == "-1/24",
        "change of objective",
    )
    return {
        "cases": 3,
        "patterns_per_case": 64,
        "permutations_per_pattern": 6,
        "positive": positive,
        "negative": negative,
        "shifted": shifted,
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
