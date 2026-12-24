"""Second deployment check by exact dyadic ranking on each reachable transcript.

For a fixed panel we build the policy trees, then check each stored row.
We also save the seed-system counts needed for the crossed bootstrap.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

from .common import (
    COHORTS,
    SEEDS,
    SOURCE,
    VARIANTS,
    arrays,
    check_log,
    digest,
    object_hash,
    records,
    require,
)
from .population import words

METHODS = (*VARIANTS, "initial")
METRICS = (
    "certified",
    "identified",
    "ambiguous",
    "unresolved",
    "valid",
    "reward",
    "exact_set",
    "available",
    "unsupported",
    "unsupported_unique",
    "wrong_set_claim",
    "invalid_refusal",
    "missed",
)


def certify_reader(weights):
    """Check all-size affine inequalities, including exact boundary ties."""
    a, b, c, d, e, f, g = map(Fraction, weights["verdict"])
    values = list(map(Fraction, weights["membership"]))
    margins = {
        "inclusion": min([values[0], *(-x for x in values[1:])]),
        "unique": a + b - max(c + d, e + f),
        "tie": min(c - a, c - e, c + d / 2 - max(a + b / 2, e + f / 2)),
        "open": min(g, e + g - max(a, c), e + g + f / 2 - max(a + b / 2, c + d / 2)),
    }
    bad = next((j for j, v in enumerate(values) if (j == 0) != (v >= 0)), None)
    if bad is not None:
        return "set", bad, margins
    if margins["unique"] < 0:
        return "same", 1, margins

    def condition(size):
        identify = a * size + b
        tie = c * size + d
        opened = e * size + f
        if tie <= identify or tie < opened:
            return "same"
        return "split" if opened + size * g <= tie else "none"

    if condition(2) == "none" and c >= a and c >= e and e + g >= c:
        return "none", 0, margins
    # The intersection of valid inequalities is an interval. Starting at
    # two, binary-search the first integer outside it.
    lo, hi = 1, 2
    while condition(hi) == "none":
        lo, hi = hi, 2 * hi
    while hi > lo + 1:
        mid = (hi + lo) // 2
        if condition(mid) == "none":
            lo = mid
        else:
            hi = mid
    return condition(hi), hi, margins


def encode(values):
    pairs = [x.as_integer_ratio() for x in values]
    den = max(d for _, d in pairs)
    return tuple(n * (den // d) for n, d in pairs)


def dot(values, counts):
    result = 0
    for j, c in enumerate(counts):
        result += values[j] * c
    return result


class Policy:
    def __init__(self, record):
        self.p, self.q = map(encode, record["heads"])
        weights = record["params"]
        self.coeff = tuple(map(encode, weights["scales"]))
        self.inc = tuple(v >= 0 for v in weights["membership"])
        self.verdict = encode(weights["verdict"])
        self.exp_error = 0.0
        for series, theta in zip(record["heads"], weights["temperatures"], strict=True):
            require(len(series) == 5, "wrong number of exponentials")
            for j, v in enumerate(series):
                expected = math.exp(theta * j)
                require(
                    math.isfinite(v) and v > 0 and math.isclose(expected, v, rel_tol=2e-15),
                    "deployment deviates from exponentials",
                )
                self.exp_error = max(self.exp_error, abs(expected - v) / expected)

    def choose(self, counts, actions, remaining):
        # 4p(1-p) = 1 - (1-2p)^2. The same denominator works on every action.
        x, y = self.coeff[remaining - 1]
        w = x * dot(self.q, counts) ** 2
        z = y * dot(self.p, counts) ** 2
        winner = None
        selected = None
        for j, balance in actions:
            loss = w * dot(self.p, balance) ** 2 + z * dot(self.q, balance) ** 2
            if winner is None or loss < winner:
                winner, selected = loss, j
        return selected

    def grade(self, groups, cuts):
        mask = sum(rows for rows, take in zip(groups, self.inc) if take)
        n = mask.bit_count()
        a, b, c, d, e, f, g = self.verdict
        size = max(1, n)
        logits = [a * size + b, c * size + d]
        for cut in cuts:
            left = (mask & cut).bit_count()
            logits.append((e + g * min(left, n - left)) * size + f)
        result = logits.index(max(logits))
        live = groups[0]
        identified = live.bit_count() == 1
        closed = all((live & col) in (0, live) for col in cuts)
        same = live == mask
        supported = same and closed and result == int(not identified)
        open_ok = same and result >= 2 and 0 < (cuts[result - 2] & live) < live
        valid = supported or open_ok
        reward = int(supported) if valid else -1
        unsupported = result < 2 and not supported
        metrics = (
            supported,
            supported and identified,
            supported and not identified,
            open_ok,
            valid,
            reward,
            same,
            closed,
            unsupported,
            result == 0 and not valid,
            result < 2 and not same,
            result >= 2 and not valid,
            closed and not supported,
        )
        return mask, result, reward, metrics


def rollout(columns, policies, stored):
    """Compare all branches to the archived records. Use no hidden index for choosing."""
    signatures = words(columns)
    # Memoization is restricted to the public design. No other panel is visible.
    precalc = {}
    decisions = leaves = 0
    scores = []
    for i, agent in enumerate(policies):
        metrics = [0] * len(METRICS)
        for q, budget in enumerate((3, 4)):
            packed = stored[i][q]
            active = [(0, 0, 0, 0)]
            census = 0
            while active:
                mask, bits, depth, tape = active.pop()
                last = depth == budget
                key = mask, bits
                if key not in precalc:
                    groups = [0] * (depth + 1)
                    for j, x in enumerate(signatures):
                        groups[((x ^ bits) & mask).bit_count()] |= 1 << j
                    totals = tuple(g.bit_count() for g in groups)
                    require(groups[0], "impossible branch")
                    options = []
                    if depth < 4:
                        for k, col in enumerate(columns):
                            if not (mask >> k) & 1:
                                delta = tuple(
                                    2 * (col & g).bit_count() - t for g, t in zip(groups, totals)
                                )
                                options.append((k, delta))
                    precalc[key] = (groups, totals, options)
                groups, totals, options = precalc[key]
                live = groups[0]
                if not last:
                    decisions += 1
                    test = agent.choose(totals, options, budget - depth)
                    col = columns[test]
                    for result, side in ((0, live & ~col), (1, live & col)):
                        if side:
                            actual = tape | ((test + 128 * result) << (8 * depth))
                            active.append(
                                (mask | 1 << test, bits | result << test, depth + 1, actual)
                            )
                    continue
                leaves += 1
                if budget == 3:
                    tape |= 255 << 24
                chosen, claim, reward, grades = agent.grade(groups, columns)
                expected = tape | chosen << 32 | claim << 48 | (reward + 1) << 52
                for j, value in enumerate(grades):
                    metrics[j] += totals[0] * value
                census += totals[0]
                while live:
                    pos = (live & -live).bit_length() - 1
                    require(
                        packed[pos] == expected,
                        f"policy trace {METHODS[i]}, budget {budget}, index {pos}",
                    )
                    live &= live - 1
            require(census == 16, "incomplete traversal")
        scores.append(metrics)
    return scores, decisions, leaves


def policy_records(folder, seed):
    path = folder / "deploy" / f"{seed}.json"
    release = json.loads(path.read_text())
    require(set(release) == set(METHODS), "deployment identities")
    initial = release["initial"]["params"]
    for name in VARIANTS:
        p = folder / "training" / f"{name}-{seed}.json"
        record = json.loads(p.read_text())
        check_log(record, name, seed)
        require(
            record["weights"] == release[name]["params"] and record["initial"] == initial,
            "wrong terminal deployment",
        )
    return [Policy(release[name]) for name in METHODS], {
        name: certify_reader(release[name]["params"]) for name in METHODS
    }


def trial_tokens(path, n, seed):
    size = (11, n, 2, 2, 16)
    specification = {
        "masks": (size, np.uint32),
        "claims": (size, np.uint8),
        "reward": (size, np.int8),
        "purchase": ((*size, 4), np.uint8),
        "seed": ((), np.int64),
        "names": ((11,), np.asarray(METHODS).dtype),
    }
    d = arrays(path, specification)
    require(d["seed"] == seed and tuple(d["names"]) == METHODS, "trial roster")
    require(
        d["masks"].max() <= 65535
        and d["claims"].max() <= 8
        and np.abs(d["reward"].astype(int)).max() <= 1,
        "bad trial encoding",
    )
    tape = d["purchase"].astype(np.uint64) @ np.asarray([1, 256, 65536, 16777216], np.uint64)
    return (
        tape
        | (d["masks"].astype(np.uint64) << 32)
        | (d["claims"].astype(np.uint64) << 48)
        | ((d["reward"] + 1).astype(np.uint64) << 52)
    )


def audit(folder, seed, name):
    data = folder / "data" / f"{name}.jsonl.gz"
    path = folder / "evaluation" / f"{name}-{seed}.npz"
    bound = json.loads((folder / "cohorts.json").read_text())["panels"][name]
    require(digest(data) == bound["archive"], "changed instrument archive")
    policy, checks = policy_records(folder, seed)
    size = COHORTS[name][1]
    result = trial_tokens(path, size, seed)
    answer = np.zeros((size, 11, len(METRICS)), np.int16)
    nodes = leaves = count = 0
    for sysid, row in enumerate(records(data)):
        require(row["id"] == f"{name}-{sysid:05d}", "scenario order")
        count += 1
        for i, arm in enumerate(("left", "right")):
            scores, d, r = rollout(row["columns"][arm], policy, result[:, sysid, i].tolist())
            answer[sysid] += np.asarray(scores, dtype=np.int16)
            nodes += d
            leaves += r
    require(count == size, "scenario count")
    for idx, model in enumerate(METHODS):
        if checks[model][0] == "none":
            require((answer[:, idx, METRICS.index("valid")] == 64).all(), "universal model failed")
    summary = dict(decisions=nodes, reports=leaves, episodes=size * 64 * 11, sha256=digest(path))
    actual = json.loads((folder / "replay" / f"{seed}.json").read_text())
    require(actual[name] == summary, "replay counts")
    return answer, dict(
        **summary,
        seed=seed,
        cohort=name,
        counts=object_hash(answer.tolist()),
        max_exp_difference=max(p.exp_error for p in policy),
    )


def start(folder, seed_list, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for seed in seed_list:
        for name in COHORTS:
            block, summary = audit(folder, seed, name)
            p = destination / f"{name}-{seed}.json"
            payload = (
                json.dumps({"summary": summary, "cells": block.tolist()}, sort_keys=True) + "\n"
            )
            if p.exists():
                require(payload == p.read_text(), "cached replay changed")
            else:
                with p.open("x") as stream:
                    stream.write(payload)
            print(name, seed, summary["episodes"], "trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=SOURCE)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--work", type=Path, required=True)
    opts = parser.parse_args()
    start(opts.folder, opts.seeds or SEEDS, opts.work)
