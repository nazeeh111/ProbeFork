"""Small scalar checks, exact witnesses and an interface comparison.

Only this module imports the subject policy, as an object under test.
"""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from functools import cache

import numpy as np
import torch

from experiments.incidence import policy

from . import require
from .core import C, Data, N, W, cpu, head, initial, logits, moments
from .fit import inputs


def literal_counts(columns, live):
    """For each outcome, list the intersection sizes seen by every row."""
    rows = [[(int(col) >> r) & 1 for col in columns] for r in range(N) if (int(live) >> r) & 1]
    out = []
    for bit in (1, 0):
        for test in range(len(columns)):
            members = [r for r in rows if r[test] == bit]
            out.append(
                [[sum(s[j] == v for s in members) for j, v in enumerate(r)] for r in members]
            )
    return out


def scalar(columns, live, budget, dtype):
    """Build both tensors using individual row lists. Handle empty outcomes."""
    m = len(columns)
    tables = literal_counts(columns, live)
    first = np.zeros((2 * m, C), dtype=np.float64)
    second = np.zeros((2 * m, C, C), dtype=np.float64)
    sizes = np.zeros((2 * m, 3), dtype=np.float64)
    n = int(live).bit_count()
    for j, rows in enumerate(tables):
        sizes[j] = len(rows) / 16, n / 16, budget / 4
        for row in rows:
            counts = np.bincount(row, minlength=C)
            first[j] += counts
            second[j] += np.outer(counts, counts)
        if rows:
            first[j] /= m * len(rows)
            second[j] /= m * m * len(rows)
    mask = torch.tensor([0 < len(rows) < n for rows in tables[:m]])
    return Data(*[torch.tensor(z, dtype=dtype) for z in (sizes, first, second)], mask)


def direct(weights, counts, ref, pooled):
    """Look up each message, average over tests, and square in the specified order."""
    w = weights["embedding"]
    first, second = [], []
    for rows in counts:
        if not rows:
            first.append(w.new_zeros(W))
            second.append(w.new_zeros(W))
            continue
        z = w[torch.tensor(rows)].mean(1)
        avg = z.mean(0)
        first.append(avg)
        second.append(avg.square() if pooled else z.square().mean(0))
    return head(
        weights,
        torch.stack(first)[None],
        torch.stack(second)[None],
        ref.sizes[None],
        ref.mask[None],
    )


def differentiation(cols, live, budget):
    """Compare independent exact counts, raw lookups, values and every derivative."""
    computed = moments(cols, live, budget)
    cached = policy.statistics(cols, live, budget)
    require(all(torch.equal(x, y) for x, y in zip(computed, cached, strict=True)), "cached counts")
    exact = []
    for i, (c, f) in enumerate(zip(cols, live, strict=True)):
        one = scalar(c, f, budget, torch.float64)
        exact.append(one)
        for tensor, value in zip(computed, one, strict=True):
            require(torch.equal(tensor[i], value.to(tensor.dtype)), "row count discrepancy")
    batch = Data(*(torch.stack(x) for x in zip(*exact, strict=True)))
    for pooled in (False, True):
        w = initial(408)
        target = policy.make(408, pooled)
        for k, v in target.named_parameters():
            require(torch.equal(w[k], v), k)
        own = logits(w, computed, pooled)
        other = target(cached)
        require(torch.equal(own, other), "float32 scores")
        scale = torch.linspace(-1, 1, own.numel()).reshape_as(own)
        (own * scale).sum().backward()
        (other * scale).sum().backward()
        for k, v in target.named_parameters():
            require(torch.equal(w[k].grad, v.grad), "float32 gradient " + k)
        # Compare the unrounded count formula with an actual row-wise computation.
        wd = {k: v.detach().double().requires_grad_(True) for k, v in w.items()}
        by_count = logits(wd, batch, pooled)
        rowwise = torch.cat(
            [
                direct(wd, literal_counts(c, f), d, pooled)
                for c, f, d in zip(cols, live, exact, strict=True)
            ]
        )
        torch.testing.assert_close(by_count, rowwise, atol=2e-13, rtol=0)
        g = torch.autograd.grad((by_count * scale).sum(), tuple(wd.values()))
        h = torch.autograd.grad((rowwise * scale).sum(), tuple(wd.values()))
        for a, b in zip(g, h, strict=True):
            torch.testing.assert_close(a, b, atol=2e-12, rtol=0)


def symmetries(cols, live, rng):
    """Permute candidates, reorder and flip tests, and perturb excluded rows."""
    n, m = cols.shape
    p = rng.permutation(m)
    r = rng.permutation(16)

    def permute(a):
        shifts = np.arange(16, dtype=np.uint32)
        return (((a[..., None] >> r.astype(np.uint32)) & 1) << shifts).sum(-1, dtype=np.uint32)

    flips = rng.integers(2, size=(1, m), dtype=np.uint32) * 65535
    outside = rng.integers(65536, size=(n, m), dtype=np.uint32) & ~live[:, None]
    changed = permute((cols ^ outside)[:, p] ^ flips)
    old = policy.statistics(cols, live, 3)
    new = policy.statistics(changed, permute(live), 3)
    idx = np.where(flips[0], p + m, p)
    lit = np.r_[idx, (idx + m) % (2 * m)]
    for x, y in zip(old[:3], new[:3], strict=True):
        require(torch.equal(x[:, lit], y), "literal permutation")
    require(torch.equal(old.legal[:, p], new.legal), "eligibility")
    with torch.no_grad():
        for pooled in (False, True):
            net = policy.make(408, pooled).double()
            a, b = [
                policy.Inputs(*(t.double() for t in data[:3]), data.legal) for data in (old, new)
            ]
            require(torch.equal(net(a)[:, p], net(b)), "deployment symmetry")


def laws(cols, n):
    words = [sum(((c >> r) & 1) << j for j, c in enumerate(cols)) for r in range(n)]
    return [Counter(w & mask for w in words) for mask in range(1 << len(cols))]


def q(cols, n, depth):
    """Number of certified rows at an opening with optimal continuation."""
    full = (1 << n) - 1

    @cache
    def best(rows, k):
        cuts = [rows & c for c in cols if 0 < (rows & c) < rows]
        if not cuts:
            return rows.bit_count()
        if not k:
            return 0
        return max(best(left, k - 1) + best(rows ^ left, k - 1) for left in cuts)

    return [best(c, depth - 1) + best(full ^ c, depth - 1) for c in cols]


def separation():
    # The first four rows change parity on x,y,z. A fifth breaks symmetry.
    a, b = (22, 10, 12, 16), (25, 10, 12, 16)
    left, right = laws(a, 5), laws(b, 5)
    require(min(j.bit_count() for j in range(16) if left[j] != right[j]) == 3, "pair match")
    data = moments(np.array([a, b], dtype=np.uint32), np.array([31, 31], dtype=np.uint32), 3)
    require(torch.equal(*data.first), "first moment must match")
    raw = []
    for cols in (a, b):
        z = [Fraction(row.count(2), 4) for row in literal_counts(cols, 31)[0]]
        require(sum(z) / 3 == Fraction(1, 2), "mean on x=1")
        raw.append(sum(t * t for t in z) / 3)
    require(raw == [Fraction(1, 4), Fraction(7, 24)], "second moment on x=1")
    w = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in initial(408).items()}
    w["embedding"][2, 0] = 1
    w["outcome.0.weight"][0, W] = 1
    w["readout.0.weight"][0, 0] = w["readout.2.weight"][0, 0] = 1
    full, pooled = [logits(w, data.double(), p) for p in (False, True)]
    require(torch.equal(*pooled) and full[1, 0] > full[0, 0], "network separation")
    return {
        "second": [str(x) for x in raw],
        "full_x": full[:, 0].tolist(),
        "pooled_x": pooled[:, 0].tolist(),
    }


def training_example(pair):
    """A strict action change with sparse weights on the first training pair."""
    a, b = [tuple(map(int, row)) for row in pair]
    left, right = laws(a, 16), laws(b, 16)
    require(
        min(j.bit_count() for j in range(128) if left[j] != right[j]) == 3, "training pair order"
    )
    exact = []
    for cols in (a, b):
        per_literal = []
        for rows in literal_counts(cols, 65535):
            value = sum(8 * z.count(1) ** 2 + z.count(3) ** 2 for z in rows)
            per_literal.append(Fraction(value, 8 * 49 * len(rows)))
        exact.append([per_literal[j] + per_literal[7 + j] for j in range(7)])
    require([s[1] for s in exact] == [Fraction(319, 11760)] * 2, "action one")
    require([s[3] for s in exact] == [Fraction(3, 98), Fraction(11, 490)], "action three")
    require([j for j in range(7) if exact[0][j] != exact[1][j]] == [3], "unexpected change")
    # SiLU(t) - SiLU(-t) = t. Two antisymmetric units per hidden layer
    # implement the sum across outcomes of the two weighted raw moments.
    weights = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in initial(408).items()}
    weights["embedding"][1, 0] = weights["embedding"][3, 1] = 1
    weights["outcome.0.weight"][:2, W : W + 2] = torch.tensor([[1.0, 0.125], [-1.0, -0.125]])
    weights["readout.0.weight"][:2, :2] = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    weights["readout.2.weight"][0, :2] = torch.tensor([1.0, -1.0])
    data = moments(pair, np.array([65535, 65535], dtype=np.uint32), 3).double()
    require(torch.equal(*data.first), "pooled input")
    full, pooled = [logits(weights, data, p) for p in (False, True)]
    expected = torch.tensor([[float(x) for x in row] for row in exact], dtype=torch.float64)
    torch.testing.assert_close(full, expected, rtol=0, atol=1e-8)
    rounded = torch.round(full * 1_000_000)
    unique = rounded == rounded.amax(1, keepdim=True)
    require(
        torch.equal(*pooled) and unique.nonzero().tolist() == [[0, 3], [1, 1]],
        "sparse score separation",
    )
    return {
        "exact": [[str(x) for x in row] for row in exact],
        "openings": rounded.argmax(1).tolist(),
    }


def alias():
    # The fixed 16-row three_clone pair in tools/suffix/evidence/twins.json.
    common = (10922, 49968, 963, 3132, 4032, 12288)
    a, b = (*common, 36440), (*common, 36260)
    left, right = laws(a, 16), laws(b, 16)
    require(
        all(Counter(x.values()) == Counter(y.values()) for x, y in zip(left, right, strict=True)),
        "profile match",
    )
    require(min(j.bit_count() for j in range(128) if left[j] != right[j]) == 4, "triple match")
    cols = np.array([a, b], dtype=np.uint32)
    root = moments(cols, np.array([65535] * 2, dtype=np.uint32), 3)
    require(all(torch.equal(*t) for t in root), "third-order root alias")
    children = 0
    for j, bit in [(j, bit) for j in range(7) for bit in (0, 1)]:
        child = moments(cols, cols[:, j] ^ (65535 * (1 - bit)), 2)
        require(torch.equal(*child.first), "pooled alias after one observation")
        children += not torch.equal(*child.second)
    require(q(a, 16, 3) == q(b, 16, 3) == [5, 5, 5, 5, 5, 2, 5], "three-step scores")
    require(children == 12, "conditional separation")
    return {"first_difference": 4, "distinct_full_moments_after_one": children}


def evidence():
    cpu()
    pairs = inputs()
    rng = np.random.default_rng(361)
    tested = 0
    for width in (1, 4, 7, 32):
        c = rng.integers(65536, size=(8, width), dtype=np.uint32)
        if width == 7:
            c = pairs[:4].reshape(8, 7).copy()
        else:
            c[0] = 65535
        live = np.array([1, 65535, 65535, 0xFFFF, 3, 127, 0x5555, 0xEA21], dtype=np.uint32)
        differentiation(c, live, 1 + tested // 8)
        symmetries(c, live, rng)
        tested += len(c)
    return {
        "scalar_states": tested,
        "separation": separation(),
        "training_example": training_example(pairs[0]),
        "alias": alias(),
    }


if __name__ == "__main__":
    print(json.dumps(evidence(), sort_keys=True, indent=2))
