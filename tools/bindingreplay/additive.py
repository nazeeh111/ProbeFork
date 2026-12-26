"""Verify finite integer witnesses for additive opening scores.

The scores are oracle certificates made from *all* forced values, including
holdouts. Their purpose is to verify sharp limits on the supplied views.
They are not experimental results of fitting a transferable learner.
"""

import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import gcd
from pathlib import Path

import numpy as np

from . import pin, require
from .geometry import batches_by_size
from .projection import polarity

VIEWS = ("joint", "marginal", "total")


class Dictionary:
    """Index the exact preprocessed descriptors before referring to target values."""

    def __init__(self):
        self.cells = {}
        self.codes = {}
        self.branches = {}

    def encode(self, size, t, n, total, left, right, hit):
        # The imputed fields have a common denominator equal to the menu size.
        raw = size, t, n, total, left, right, hit
        if raw not in self.codes:
            point = (
                Q(n, n + 1),
                Q(n, n + 4),
                Q(hit, hit + size),
                Q(hit, 2 * t * size),
                Q(left, 4 * t * size),
                Q(right, 4 * t * size),
                Q(total, 8 * t),
            )
            self.codes[raw] = self.cells.setdefault(point, len(self.cells))
        return self.codes[raw]

    def action(self, size, j, cells):
        # The average over following tests is specified by the relative
        # frequencies of their unordered pairs. Divide by the common factor
        # so duplicating every following test would not be detectable.
        branches = []
        for b in range(2):
            pairs = []
            for a, pair in enumerate(cells):
                if a != j:
                    codes = [self.encode(size, len(cells) - 2, *x) for x in pair[b]]
                    pairs.append(tuple(sorted(codes)))
            counts = Counter(pairs)
            divisor = gcd(*counts.values())
            code = tuple(sorted((p, v // divisor) for p, v in counts.items()))
            branches.append(self.branches.setdefault(code, len(self.branches)))
        return tuple(sorted(branches))

    def observations(self, group, view):
        n, h = group.count.astype(np.int64), group.h.astype(np.int64)
        total = h.sum(axis=(3, 4), keepdims=True)
        hit = h * group.n if view == "joint" else n * total
        base, scale = (n, total) if view == "total" else (h, group.n)
        left = base.sum(axis=4, keepdims=True) * scale
        right = base.sum(axis=3, keepdims=True) * scale
        entries = np.stack(np.broadcast_arrays(n, total, left, right, hit), axis=-1)
        return [
            tuple(self.action(group.n, j, cells) for j, cells in enumerate(row.tolist()))
            for row in entries
        ]

    def digest(self):
        # Preserve dictionary order. IDs start at zero and increase on
        # first occurrence in the stipulated public input traversal.
        rows = [list(self.cells), list(self.branches)]
        raw = json.dumps(rows, default=str, separators=(",", ":")).encode()
        return sha256(raw).hexdigest()


def add_conditions(group, view, rows, allowed, ceiling):
    """Require every best-scoring opening to reach the appropriate target."""
    total = 0
    for i, w in enumerate(group.weights):
        k = 2 * i
        q, r = group.forced[k : k + 2]
        if rows[k] == rows[k + 1]:
            polarity(group, k, view)
            targets = q + r, q + r
            wins = int((q + r).max())
        else:
            targets = q, r
            wins = int(q.max() + r.max())
        total += int(w) * wins
        for row, target in zip(rows[k : k + 2], targets, strict=True):
            peak = target.max()
            forbidden = {p for p, y in zip(row, target, strict=True) if y != peak}
            key = tuple(sorted(row))
            allowed.setdefault(key, set(row)).difference_update(forbidden)
    require(
        total
        == Q(ceiling["last_designated"][view]["wins"])
        == Q(ceiling["all_axes"][view]["wins"]),
        "insufficient target",
        group.n,
        view,
    )


def inequalities(allowed):
    require(all(allowed.values()), "empty target intersection")
    return sorted(
        {
            (a, b, c, d)
            for menu, good in allowed.items()
            for a, b in good
            for c, d in set(menu) - good
        }
    )


def construct(size, conditions):
    """Finite feasibility search. Acceptance below requires an exact witness."""
    scores = [0] * size
    for _ in range(16):
        changed = False
        for a, b, c, d in conditions:
            if scores[a] + scores[b] <= scores[c] + scores[d]:
                scores[a] += 1
                scores[b] += 1
                scores[c] -= 1
                scores[d] -= 1
                changed = True
        if not changed:
            return scores
    raise ValueError("integer witness search did not converge")


def certify(dictionary, allowed, scores):
    conditions = inequalities(allowed)
    if scores is None:
        scores = construct(len(dictionary.branches), conditions)
    require(
        len(scores) == len(dictionary.branches)
        and all(type(k) is int and abs(k) <= 3 for k in scores),
        "branch scores",
    )
    margins = [scores[a] + scores[b] - scores[c] - scores[d] for a, b, c, d in conditions]
    require(min(margins) > 0, "failed strict comparison")
    for menu, good in allowed.items():
        values = {p: scores[p[0]] + scores[p[1]] for p in menu}
        high = max(values.values())
        require(all(p in good for p, v in values.items() if v == high), "invalid maximizer")
    return {
        "dictionary": dictionary.digest(),
        "cell_types": len(dictionary.cells),
        "branches": len(scores),
        "menus": len(allowed),
        "inequalities": len(conditions),
        "minimum_margin": min(margins),
        "scores": scores,
    }


def proof(scores):
    pin()
    reference = Path(__file__).with_name("ceilings.json")
    upper = json.loads(reference.read_bytes())["by_size"]
    groups = [group for m in (5, 6, 7) for group in batches_by_size(m, prior=False)]
    dictionary = Dictionary()
    allowed = {}
    for view in VIEWS:
        for group in groups:
            rows = dictionary.observations(group, view)
            add_conditions(group, view, rows, allowed, upper[str(group.n)])
    return certify(dictionary, allowed, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derive", action="store_true", help="reconstruct the integer solution")
    args = parser.parse_args()
    if args.derive:
        print(json.dumps(proof(None), sort_keys=True, separators=(",", ":")))
    else:
        witness = Path(__file__).with_name("branch.json")
        data = json.loads(witness.read_bytes())
        require(proof(data["scores"]) == data, "additive certificate")
        print(f"{data['inequalities']:,} strict inequalities verified on {data['menus']:,} menus.")


if __name__ == "__main__":
    main()
