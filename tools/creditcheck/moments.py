"""Enumerate exact histories and integrate reporter randomization analytically.

Conditional on each final actor, benchmark arm and truth, compare trace
variances of the two *raw* measurement score estimators. This uses the
ideal softmax distribution and evaluates moments numerically in float64.
"""

import argparse
from itertools import combinations
import json
from math import perm
from pathlib import Path

import numpy as np

from .common import SEEDS, BASES, HERE, SOURCE, require, check_log, get_pins, object_hash
from .paired import pair
from .updates import vector


def normalized(x, axis=-1):
    y = np.exp(x - x.max(axis, keepdims=True))
    return y / y.sum(axis, keepdims=True)


def terminal(v, table, d):
    n = len(table)
    live = d == 0
    size = live.sum(1)
    votes = live @ table
    minority = np.minimum(votes, size[:, None] - votes)
    evidence = minority.max(1) == 0
    # Integrate over the proposed set. A valid submission must include every
    # zero-mismatch candidate and exclude every occupied positive group.
    sign = np.array([1, -1, -1, -1, -1])
    correct = 1 / (1 + np.exp(-sign * v[10:15]))
    groups = np.stack([(d == j).any(1) for j in range(5)], axis=1)
    prob_set = np.where(groups, correct, 1.0).prod(1)
    a, b, c, e, f, g, t = v[15:]
    logits = np.column_stack((a + b / size, c + e / size, (f + g / size)[:, None] + t * minority))
    right = np.column_stack((size == 1, evidence & (size > 1), minority > 0))
    valid = prob_set * np.sum(normalized(logits) * right, axis=1)
    pay = 1.0 + evidence
    epsilon = 1 / (2 * n)
    expected = evidence + epsilon * pay * valid
    second = evidence + epsilon * pay * valid * (2.0 * evidence + epsilon * pay)
    return evidence, valid, expected, second


def conditional(v, words, h):
    n = len(words)
    require(n == 16 and h in (3, 4), "study dimensions")
    table = ((np.array(words)[:, None] >> np.arange(7)) & 1).astype(float)
    d = np.zeros((n, n), dtype=np.int8)
    asked = np.zeros((n, 7), bool)
    hidden = np.arange(n)
    score = np.zeros((n, 10))
    probability = np.ones(n)
    for k in range(h):
        weights = normalized(d[:, None, :] * v[:2, None])
        p = weights @ table
        x = 4 * p * (1 - p)
        base = 2 * (h - k)
        coeff = v[base : base + 2]
        change = (weights * d[:, None, :]) @ table - p * (weights @ d[:, :, None])
        y = 4 * (1 - 2 * p) * change * coeff[:, None]
        phi = np.concatenate((x, y), axis=1)
        logits = coeff @ x
        logits[asked] = -np.inf
        chances = normalized(logits)
        nodes, q = np.nonzero(~asked)
        actual = phi[nodes, :, q] - (phi @ chances[:, :, None])[nodes, :, 0]
        score = score[nodes]
        score[:, base : base + 2] += actual[:, :2]
        score[:, :2] += actual[:, 2:]
        probability = probability[nodes] * chances[nodes, q]
        hidden = hidden[nodes]
        responses = table.T[q]
        d = d[nodes] + (responses != table[hidden, q, None])
        asked = asked[nodes]
        asked[np.arange(len(nodes)), q] = True

    require(len(hidden) == n * perm(7, h), "history count")
    require(np.array_equal(hidden, np.repeat(np.arange(n), perm(7, h))), "truth order")
    evidence, valid, expected, second = terminal(v, table, d)
    norm = np.sum(score**2, axis=1)

    # Sum over every distinct action order. Always keep truth conditional.
    def integral(x):
        products = probability * x if x.ndim == 1 else probability[:, None] * x
        return products.reshape(n, -1, *x.shape[1:]).sum(1)

    require(np.max(np.abs(integral(np.ones(len(hidden))) - 1)) < 1e-12, "mass")
    require(np.max(np.abs(integral(score))) < 5e-12, "expected score")
    mu = integral(expected[:, None] * score)
    variance = integral(second * norm) - np.sum(mu**2, axis=1)
    require(np.min(variance) > -1e-12, "negative variance")
    return dict(
        p=integral(evidence),
        g=integral(evidence[:, None] * score),
        mu=mu,
        mean=integral(expected),
        success=integral(evidence * valid),
        variance=variance,
        norm=integral(norm),
        weighted=integral(expected * norm),
    )


def pairwise(a, b):
    x = a["variance"] + b["variance"]
    dl = b["p"] * (a["norm"] - 2 * a["weighted"])
    dr = a["p"] * (b["norm"] - 2 * b["weighted"])
    off = 2 * np.sum(a["g"] * b["g"], axis=1)
    base = b["p"] * a["norm"] + a["p"] * b["norm"] + off
    alignment = b["p"] * a["weighted"] + a["p"] * b["weighted"]
    y = x + dl + dr + off
    require(
        np.allclose(y - x, base - 2 * alignment, atol=1e-11, rtol=1e-12), "variance decomposition"
    )
    require(np.min(y) > -1e-12 and np.min(base) > -1e-12, "negative pair power")
    return np.stack((x, y, dl, dr, off, base, alignment), axis=1)


def check():
    s, t, _, _ = pair(3, True)
    v = np.zeros(22)
    for words in (s, t):
        q = conditional(v, words, 3)
        prob = np.zeros(16)
        for tests in combinations(range(7), 3):
            mask = sum(1 << j for j in tests)
            for i, x in enumerate(words):
                live = {w for w in words if (x ^ w) & mask == 0}
                prob[i] += int(len(live) == 1) / 35
        np.testing.assert_allclose(q["p"], prob, atol=1e-14, rtol=0.0)
    v = np.linspace(-1.2, 2.6, 22)
    q = conditional(v, t, 3)
    for j in (0, 1, 2, 4, 7):
        delta = np.zeros(22)
        delta[j] = 1e-5
        plus = conditional(v + delta, t, 3)
        minus = conditional(v - delta, t, 3)
        for key, grad in (("p", "g"), ("mean", "mu")):
            finite = (plus[key] - minus[key]) / 2e-5
            np.testing.assert_allclose(finite, q[grad][:, j], atol=1e-8, rtol=1e-7)


def run(folder, seeds, h):
    x, y, _, _ = pair(3, True)
    result = {}
    for reader in BASES:
        for method in ("priority", "paired"):
            name = f"{reader}-{method}"
            all_pairs = []
            checkpoints = []
            evidence = []
            certified = []
            for seed in seeds:
                data = json.loads((folder / "training" / f"{name}-{seed}.json").read_text())
                check_log(data, name, seed)
                checkpoints.append(object_hash(data["weights"]))
                v = vector(data["weights"])
                left, right = conditional(v, x, h), conditional(v, y, h)
                all_pairs.append(pairwise(left, right))
                evidence.append((left["p"] + right["p"]) / 2)
                certified.append((left["success"] + right["success"]) / 2)
            raw = np.asarray(all_pairs)
            combined = raw.mean(1)
            old, new, dl, dr, cross, den, scalar = combined.mean(0)
            margin = raw[:, :, 2:4]
            joint = raw[:, :, 1] - raw[:, :, 0]

            def increased(z):
                return z > 1e-10

            def decreased(z):
                return z < -1e-10

            stats = dict(
                seed_rows=len(seeds) * 16,
                policies=checkpoints,
                mean_evidence=float(np.mean(evidence)),
                mean_certified=float(np.mean(certified)),
                priority=old,
                paired=new,
                cross=cross,
                marginal_change=dl + dr,
                conditional_common_t=scalar / den,
                seed_means=combined.tolist(),
                higher_seeds=int(increased(combined[:, 1] - combined[:, 0]).sum()),
                lower_seeds=int(decreased(combined[:, 1] - combined[:, 0]).sum()),
                higher_rows=int(increased(joint).sum()),
                lower_rows=int(decreased(joint).sum()),
                both_down_pair_up=int((decreased(margin).all(2) & increased(joint)).sum()),
                both_up_pair_down=int((increased(margin).all(2) & decreased(joint)).sum()),
            )
            result[name] = stats
            print(
                h,
                name,
                "variance traces",
                float(old),
                float(new),
                "higher on",
                stats["higher_seeds"],
                "of",
                len(seeds),
                "seeds",
                flush=True,
            )
    return result


def main():
    from .__main__ import matches

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=SOURCE)
    parser.add_argument("--write", type=Path, help="write a new diagnostic file")
    args = parser.parse_args()
    get_pins()
    if args.write is not None and args.write.exists():
        parser.error("output already exists")
    check()
    output = dict(
        seeds=list(SEEDS),
        units="Conditional trace of the covariance of the sum of two raw measurement gradients",
        by_seed=[
            "priority",
            "paired",
            "left_change",
            "right_change",
            "cross",
            "baseline_power",
            "alignment",
        ],
        horizons={str(h): run(args.folder, SEEDS, h) for h in (3, 4)},
    )
    if args.write:
        with args.write.open("x") as f:
            json.dump(output, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        reference = json.loads((HERE / "moments.json").read_text())
        require(matches(json.loads(json.dumps(output, allow_nan=False)), reference), "moment check")
        print("Conditional moment check passed")


if __name__ == "__main__":
    main()
