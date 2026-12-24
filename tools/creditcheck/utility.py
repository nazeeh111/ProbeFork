"""Check the utility threshold by a different calculation.

The original study optimizes signed score at each count. Here we enumerate
the small two-step trees directly. For ties we compute the lexicographic
optimum at each possible first action and show that every lower count reaches
the largest feasible signed score. See THRESHOLDS.md for the proofs.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json

from .common import JOINT, ROOT, SOURCE, digest, get_pins, require


def adversarial(n):
    """Enumerate zero, one and two purchases, including constant second tests."""
    if n <= 3:
        data = list(range(n))
        width = (n - 1).bit_length()
    elif n == 4:
        data = [0, 0, 1, 3]
        width = 2
    else:
        data = [0] * (n - 4) + [1, 2, 5, 9]
        width = 4
    front = {0: 0 if n < 4 else -n}
    openings = []
    for j in range(width):
        continuations = [None] + ([k for k in range(width) if k != j] if n >= 5 else [])
        best = 0
        for second in product(continuations, repeat=2):
            groups = {}
            for x in data:
                b = (x >> j) & 1
                t = second[b]
                tag = (b, None if t is None else (x >> t) & 1)
                groups.setdefault(tag, []).append(x)
            resolved = sum(len(g) for g in groups.values() if min(g) == max(g))
            score = resolved if n >= 4 and j == 1 else -n
            best = max(best, resolved)
            front[resolved] = max(front.get(resolved, -n), score)
        openings.append(best)
    if n >= 5:
        require(openings == [n - 2, n - 3, 2, 2], "opening count")
    return front


def claims(b, variant, extra=0):
    """Full signs and multiplicities. First block always uses low-order indices."""
    m = 1 << b
    if variant == "small":
        # Private linear projections x_i=(y_i xor y_last), y = full cube.
        # Upper bit distinguishes the tied pairs from singleton rows.
        tied = [z + (1 << (2 * b - 1)) for z in range(m // 2) for _ in (0, 1)]
        easy = [
            (y << (b - 1)) | ((y % (m // 2)) ^ (m // 2 - 1 if y >= m // 2 else 0)) for y in range(m)
        ]
        return tied + easy + [0] * extra, 2 * b
    if variant == "shielded":
        ties = [0] * m
        blockers = [(high << (2 * b)) | (1 << i) for high in range(m) for i in range(b)]
        width = 3 * b
    elif variant == "compact":
        blockers = []
        ties = [x for x in range(1, m) if x.bit_count() <= 2 for _ in range(2)]
        require(m - len(ties) >= 2, "central class too small")
        ties = [0] * (m - len(ties)) + ties
        width = 2 * b
    else:
        raise ValueError("unknown shield")
    singles = [i * m + (m - 1) for i in range(1, m)]
    return ties + blockers + singles + [m - 1] * extra, width


def columns(words, width):
    return [sum(((row >> j) & 1) << i for i, row in enumerate(words)) for j in range(width)]


def lexicographic(words, width, b):
    """DP over unique complete words. Return optimum after each first purchase."""
    freq = Counter(words)
    masses = tuple(freq.values())
    cuts = columns(tuple(freq), width)
    root = (1 << len(freq)) - 1

    def split(cell, cut, t):
        lo = cell & ~cut
        hi = cell & cut
        a, b = best(lo, t - 1)
        c, d = best(hi, t - 1)
        return a + c, b + d

    @lru_cache(None)
    def best(cell, t):
        if not (cell & (cell - 1)):
            q = masses[cell.bit_length() - 1]
            return q, q if q == 1 else -q
        if t == 0:
            return (0, 0)
        choices = (split(cell, col, t) for col in cuts if 0 < (cell & col) < cell)
        return max(choices, default=(0, 0))

    require(all(0 < c < root for c in cuts), "unexpected constant root")
    result = [split(root, q, b) for q in cuts]
    best.cache_clear()
    return result


def meter(front, price):
    """Switch from the lower count at the claimed strict threshold."""
    target = max(front)

    def winners(x):
        cost = {k: r + x * k for k, r in front.items()}
        return {k for k, v in cost.items() if v == max(cost.values())}

    require(target not in winners(price - Fraction(1, 10)), "critical price too high")
    require(target in winners(price) and len(winners(price)) > 1, "missing boundary tie")
    require(winners(price + Fraction(1, 10)) == {target}, "critical price too low")


def checkpoint_101():
    path = JOINT / "evidence/training/count-101.json"
    require(digest(path) == get_pins()[path.relative_to(ROOT).as_posix()], "reader changed")
    params = json.loads(path.read_text())["weights"]
    # Require exact membership, correct unique and open reports, and NO correct
    # tie at any size. Each difference is affine in reciprocal cardinality.
    v = params["membership"]
    a, b, c, d, e, f, g = map(Fraction, params["verdict"])
    require(v[0] >= 0 and max(v[1:]) < 0 and g > 0, "reader pattern")
    require(a + b >= max(c + d, e + f), "singleton score")
    for q in (Fraction(), Fraction(1, 2)):
        require(
            a + b * q >= c + d * q and e + f * q + g > max(a + b * q, c + d * q),
            "non-singleton score",
        )
    return params


def schedules(words, width, orders, reader):
    v = reader["membership"]
    a, b, c, d, e, f, g = map(Fraction, reader["verdict"])
    grades = []
    for order in orders:
        tested = sum(1 << j for j in order)
        results = Counter()
        for truth in words:
            live = [x for x in words if not (x ^ truth) & tested]
            selected = [x for x in words if v[((x ^ truth) & tested).bit_count()] >= 0]
            require(selected == live, "wrong inference by pinned reader")
            h = len(selected)
            minorities = [min(k, h - k) for k in [r.bit_count() for r in columns(live, width)]]
            logits = [a * h + b, c * h + d] + [e * h + f + g * h * k for k in minorities]
            label = logits.index(max(logits))
            conclusive = min(live) == max(live)
            valid = label == int(h > 1) if conclusive else label >= 2 and minorities[label - 2] > 0
            results["evidence"] += int(conclusive)
            results["score"] += int(conclusive) if valid else -1
            results["utility"] += (int(conclusive) if valid else -1) - 2 * len(words) * (
                not conclusive
            )
        grades.append(dict(tests=list(order), **results))
    return grades


def run(folder=SOURCE):
    rows = json.loads((folder / "threshold.json").read_text())
    require(len(rows) == 84, "incorrect threshold roster")
    for n, row in enumerate(rows[:63], start=2):
        front = adversarial(n)
        price = 2 * n - 3
        meter(front, price)
        require(
            row
            == dict(
                n=n,
                b=2 if n >= 5 else 1,
                reader="adversarial",
                frontier={str(k): x for k, x in front.items()},
                threshold=price,
            ),
            "two-step disagreement",
        )
    actual = checkpoint_101()
    paper = []
    smaller = []
    for b in range(2, 9):
        m = 1 << b
        front = {c: c for c in range(m)}
        front[m] = -m
        price = 2 * m - 1
        meter(front, price)
        for variant in ("shielded" if b < 5 else "compact", "small"):
            for idx, extra in enumerate((0, 1, 3)):
                words, width = claims(b, variant, extra)
                results = lexicographic(words, width, b)
                require(max(results) == (m, -m), "invalid count optimum")
                require((m - 1, m - 1) in results, "cannot approach from below")
                if variant == "small":
                    note = dict(b=b, n=len(words), price=price, forced=results)
                    if b <= 4 and not extra:
                        note["count_101"] = schedules(
                            words,
                            width,
                            [(*range(b - 1), width - 1), tuple(range(b - 1, 2 * b - 1))],
                            actual,
                        )
                        require(
                            [(r["evidence"], r["score"]) for r in note["count_101"]]
                            == [(m, -m), (m - 1, m - 1)],
                            "small schedule",
                        )
                    smaller.append(note)
                    continue
                record = rows[63 + 3 * (b - 2) + idx]
                expected = dict(
                    b=b,
                    n=len(words),
                    reader="miss_ties",
                    construction=variant,
                    threshold=price,
                    frontier={str(k): v for k, v in front.items()},
                )
                if b <= 4 and not idx:
                    expected.update(
                        verilog=True,
                        count_101=schedules(words, width, [range(b), range(b, 2 * b)], actual),
                    )
                require(record == expected, "disagreement on prices or conclusive rows")
                paper.append(dict(b=b, n=len(words), forced=results))
    return dict(
        adversarial=63, original=paper, small=smaller, input=digest(folder / "threshold.json")
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
