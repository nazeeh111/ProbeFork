"""Exact final-purchase rules, input lower bound and constructive numerical checks.

The proof in rule.md works in real arithmetic for all N. The numerical
audit exercises the on-disk implementations separately for N at most 24.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

from .model import ensure


def priority(n: int, size: int, left: int, right: int, *, coefficient=6):
    """size is the smaller side in original rows, left and right are class counts."""
    return Fraction(size, n) + Fraction(coefficient, 1 + left) + Fraction(coefficient, 1 + right)


def choose_final(table, live, *, incumbent=None, preserve="none"):
    """Count-optimal last split using the public table. Return None if solved.

    With preserve="ids" retain every previous singleton certificate. With
    preserve="all" retain every previous certificate. Both options take the
    incumbent policy's proposed final index, before observing any answer.
    """
    ensure(type(live) is int and 0 < live <= table.full, "invalid survivor set")
    groups = [b for b in table.blocks if b & live]
    ensure(sum(groups) == live, "survivors must contain complete classes")
    ensure(preserve in ("none", "ids", "all"), "unknown preservation target")
    if len(groups) == 1:
        return None
    actions = table.splitters(live)
    if preserve != "none":
        ensure(type(incumbent) is int and incumbent in actions, "need a splitting incumbent")
        first = table.columns[incumbent] & live
        for outcome in (first, live ^ first):
            if outcome in groups and (preserve == "all" or outcome.bit_count() == 1):
                return incumbent

    def score(j):
        subset = live & table.columns[j]
        smaller = min(subset.bit_count(), (live ^ subset).bit_count())
        count = sum(bool(b & subset) for b in groups)
        return priority(table.n, smaller, count, len(groups) - count)

    return max(actions, key=score)


def minor(base, norm):
    """Certify rank of the supplied dyadic residual matrix by integer elimination.

    Multiplication by each nonzero selected normalization weight preserves
    independence, as does multiplication by the positive row normalizers.
    """
    cols = [i for i, v in enumerate(norm) if v != 0][:17]
    ensure(len(cols) == len(base) == 17, "incompatible bank")
    dyadic = [[float(row[j]).as_integer_ratio() for j in cols] for row in base]
    scale = max(d for row in dyadic for _, d in row)
    matrix = [[a * (scale // d) for a, d in row] for row in dyadic]
    sign = denominator = 1
    for j in range(16):
        k = next((i for i in range(j, 17) if matrix[i][j]), None)
        ensure(k is not None, "dependent minor")
        if k != j:
            matrix[j], matrix[k] = matrix[k], matrix[j]
            sign *= -1
        pivot = matrix[j][j]
        for r in range(j + 1, 17):
            for c in range(j + 1, 17):
                numerator = pivot * matrix[r][c] - matrix[r][j] * matrix[j][c]
                q, rem = divmod(numerator, denominator)
                ensure(rem == 0, "invalid determinant division")
                matrix[r][c] = q
        denominator = pivot
    determinant = sign * matrix[-1][-1]
    ensure(determinant != 0, "zero determinant")
    return {"columns": cols, "scale": scale, "scaled_determinant": str(determinant)}


def construct(model, method="sharp"):
    """Install a mathematical score into a fresh policy. No trajectories enter.

    Each unit is (output multiplier, bias, coefficients of scalar grid values).
    The actual layer compensates for the model's normalization of that grid.
    """
    import torch

    points = [j / 16 for j in range(17)]
    if method == "sharp":
        units = [(1, 12, {0: 1, 4: -6, 5: -6})]
    else:
        points = [3 * t if t <= 0.5 else max(5 - 7 * t, t) for t in points]
        if method == "bounded":
            units = [(1, 0, {0: 1 / 3, 5: 276})]
        else:
            ensure(method == "universal", "unknown rule")
            units = [
                (1, 0, {5: 1}),
                (2, 0.5, {0: 1 / 3}),
                (-1, 1.5, {0: 1 / 3, 5: -1}),
                (-1, -0.5, {0: 1 / 3, 5: 1}),
            ]
    target = torch.tensor(points, dtype=torch.float64)
    report = {}
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        if hasattr(model, "grid"):
            model.grid[:, 0] = target
        else:
            hidden = model.hidden_grid()
            # The nonzero minor certifies rank separately from this numerical fit.
            inverse = torch.linalg.lstsq(hidden.double(), target, driver="gels").solution
            model.readout.weight[0] = inverse
            err = (model.readout(hidden)[:, 0] - target).abs().max().item()
            ensure(err < 1.0e-4, "readout failed to realize the scalar grid")
            report["max_scalar_error"] = err
        mean = math.fsum(points) / 17
        descale = math.sqrt(math.fsum((u - mean) ** 2 for u in points) / 17 + 1e-6)
        for i, (out, bias, terms) in enumerate(units):
            for field, scale in terms.items():
                model.scorer[0].weight[i, 4 * field] = scale * descale
            model.scorer[0].bias[i] = bias + mean * sum(terms.values())
            model.scorer[2].weight[0, i] = out
    return report


def scalar_keys(stats):
    """Rational keys for equality of features at the same width and population."""
    (
        w,
        k,
        squares,
        unique,
        maxw,
        maxk,
        sumw,
        sumk,
        total,
        cuts,
        one,
        two,
        nearest,
        isolated,
        hard,
    ) = stats
    pairs = max(1, k * (k - 1) // 2)
    return (
        w,
        k,
        k,
        Fraction(squares, w * w),
        Fraction(unique, k),
        Fraction(maxw, w),
        Fraction(maxk, k),
        Fraction(sumw, w),
        Fraction(sumk, k),
        total,
        cuts,
        Fraction(one, pairs),
        Fraction(two, pairs),
        Fraction(nearest, w),
        Fraction(isolated, w),
        Fraction(hard, k),
    )


def minimum():
    """Two swaps exclude every single-coordinate policy at the last purchase."""
    from probefork import Selector, Table

    from .model import actions

    witnesses = [
        ((0, 0, 0, 1, 2, 4, 8, 8, 8, 8), 3, 0),
        ((0, 0, 6, 6, 10, 10, 13, 13, 13, 13), 0, 1),
    ]
    report = []
    still_possible = set(range(34))
    for words, best, other in witnesses:
        full = (*words, 32, 64, 33, 34, 40, 48)
        columns = [sum(((v >> j) & 1) << i for i, v in enumerate(full)) for j in range(7)]
        base = Table(16, columns)
        columns[best], columns[other] = columns[other], columns[best]
        swapped = Table(16, columns)
        live = (1 << len(words)) - 1
        reports = []
        for t, top in ((base, best), (swapped, other)):
            cuts = {min(c, c ^ t.full) for c in t.columns}
            ensure(0 not in cuts and len(cuts) == 7, "repeated global tests")
            for start in (4, 5):
                s = t.full
                for j in range(start, 7):
                    ensure(j in t.splitters(s), "prefix fails to split")
                    s &= ~t.columns[j]
                ensure(s == live, "changed surviving rows")
            ensure(t.splitters(live) == (0, 1, 2, 3), "changed legal tests")
            features = Selector(t)
            reports.append([features.features(live, 1, j) for j in range(4)])
            gains = []
            for j in range(4):
                side = live & t.columns[j]
                gains.append(sum(x.bit_count() for x in (side, live ^ side) if x in t.blocks))
            ensure(gains[top] == max(gains) and gains.count(max(gains)) == 1, "nonunique winner")
        a, b = reports
        different = {i for i in range(34) if any(a[j][i] != b[j][i] for j in range(4))}
        # Compute equality again using only rational side statistics.
        exact = {}
        for j, _, (left, right) in actions(words):
            pair = zip(scalar_keys(left), scalar_keys(right), strict=True)
            exact[j] = tuple(x for z in pair for x in z)
        changed = {i for i in range(32) if exact[best][i] != exact[other][i]}
        ensure(different == changed, "feature equality depends on rounding")
        still_possible &= different
        report.append(
            {
                "columns": list(base.columns),
                "residual": list(words),
                "optimal_before": best,
                "optimal_after": other,
                "changed_coordinates": sorted(different),
            }
        )
    ensure(not still_possible, "a single coordinate has not been ruled out")
    return report


def descriptors(limit):
    """Include every possible (side size, side class count) tuple.

    Different tuples in one comparison need the same total survivors and
    total class count. They need not be simultaneously realizable. This
    superset can only make the separation check harder.
    """
    for n in range(2, limit + 1):
        for s in range(2, n + 1):
            for a in range(1, s // 2 + 1):
                b = s - a
                for k in range(1, a + 1):
                    for ell in range(1, b + 1):
                        if a == b and k > ell:
                            continue
                        gain = a * (k == 1) + b * (ell == 1)
                        yield n, s, a, k, ell, gain


def audit(results=Path("results")):
    import numpy as np
    import torch
    from safetensors.numpy import load_file

    from experiments.smol import Bank, SmolPolicy
    from experiments.train import GridPolicy

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    path = results / "models/smol-bank.npz"
    with np.load(path, allow_pickle=False) as source:
        report = {
            "bank_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "minor": minor(source["base"], source["norm"]),
        }
        state = load_file(str(results / "weights/smol-101.safetensors"))
        ensure(all(np.array_equal(state[k], source[k]) for k in Bank._fields), "wrong prefix")
        bank = Bank(*(torch.from_numpy(source[k]) for k in Bank._fields))
    features = list(descriptors(24))
    n, s, a, k, ell, gain = np.array(features).T

    # Alternative scores use only x[0] and x[5]. At 24 rows or fewer the
    # simple bounded construction has a larger numerical separation.
    def silu(times):
        return times / (1 + np.exp(-times))

    t = np.where(ell == 1, 1.5, ell / (ell + 1))
    u = 0.5 + a / n
    scores = {
        "sharp": silu(a / n + 6 / (k + 1) + 6 / (ell + 1)),
        "bounded": silu(a / n + 276 * t),
        "universal": silu(t) + 2 * silu(u) - silu(u + 1 - t) - silu(u - 1 + t),
    }
    x = torch.zeros((len(features), 1, 34), dtype=torch.float32)
    x[:, 0, 0] = torch.from_numpy(a / n)
    x[:, 0, 4] = torch.from_numpy(k / (k + 1))
    x[:, 0, 5] = torch.from_numpy(ell / (ell + 1))
    mask = torch.ones((len(x), 1), dtype=torch.bool)
    report["candidate_splits"] = len(x)
    # A competing pair must act on the same total class mass. If both
    # tests isolate a class and their gains differ, those two classes
    # are distinct, leaving at least one row per other class.
    key = np.column_stack((n, s, k + ell, gain))
    groups, index = np.unique(key, axis=0, return_inverse=True)
    comparisons = []
    start = 0
    for j, (_, s0, classes, value) in enumerate(groups):
        if not np.array_equal(groups[j, :3], groups[start, :3]):
            start = j
        for i in range(start, j):
            rival = groups[i, 3]
            if rival and rival + value > s0 - classes + 2:
                continue
            comparisons.append((i, j))
    less, more = np.array(comparisons).T

    report["minimum"] = minimum()
    for method, exact in scores.items():
        for label, actor in (("grid", GridPolicy()), ("smol", SmolPolicy(34, bank))):
            info = construct(actor, method)
            with torch.no_grad():
                values = torch.cat(
                    [actor(x[i : i + 2048], mask[i : i + 2048]) for i in range(0, len(x), 2048)]
                )[:, 0].numpy()
            low = np.full(len(groups), np.inf)
            high = -low.copy()
            np.minimum.at(low, index.ravel(), values)
            np.maximum.at(high, index.ravel(), values)
            gap = float(np.min(low[more] - high[less]))
            err = float(np.max(np.abs(values - exact)))
            ensure(
                gap > 2 * err and err < 1 / 96,
                f"{label}/{method} order failed, gap {gap}, error {err}",
            )
            info.update(comparisons=len(comparisons), min_score_gap=gap, max_reference_error=err)
            report[label if method == "sharp" else f"{label}_{method}"] = info
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
