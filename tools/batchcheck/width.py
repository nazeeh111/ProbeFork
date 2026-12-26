"""Sharp number of bits for the joint value-and-policy task at small widths."""

import argparse
from functools import cache
from itertools import combinations
import json
from pathlib import Path

from .threshold import check, optimum, project

PAIR = (4974, 5022)
TRIPLE = (58980, 59028, 59796)
SEED_Q = {
    4974: (1, 1, 1, 1), 5022: (2, 1, 1, 1),
    58980: (1, 2, 1, 1), 59028: (2, 1, 1, 1), 59796: (1, 1, 1, 1),
}


def shares(answer, width):
    for tag in range(1 << (width-1)):
        yield 2*tag + (answer ^ (tag.bit_count() % 2))


def lift(mask, h, short=1):
    """Two parity groups followed by two unaltered auxiliary tests."""
    n = h-short
    return tuple(a + (b << n) + ((w >> 2) << h)
                 for w in range(16) if mask >> w & 1
                 for a in shares(w & 1, n)
                 for b in shares((w >> 1) & 1, short))


def one_spare(h, side):
    """Two names per ordinary pattern. Opposite settings switch the productive test."""
    return tuple(x + (z << (h-1)) for x in range(1 << (h-1))
                 for z in (0, 1 + (x.bit_count() + side) % 2))


def common(a, b, m, h):
    """Best sum over two hidden settings with raw observations and informed readers."""
    columns = [tuple(sum(1 << i for i, x in enumerate(arm) if x >> j & 1)
                     for arm in (a, b)) for j in range(m)]

    @cache
    def solve(x, y, d):
        score = int(x.bit_count() == 1) + int(y.bit_count() == 1)
        if d and max(x.bit_count(), y.bit_count()) > 1:
            for p, q in columns:
                u, v = x & p, y & q
                if (u or v) and (x != u or y != v):
                    score = max(score, solve(u, v, d-1) + solve(x ^ u, y ^ v, d-1))
        return score

    return solve((1 << len(a))-1, (1 << len(b))-1, h)


def wins(arm, batch):
    return tuple(x for x, n in project(arm, batch).items() if n == 1)


def thin(h):
    arms = [one_spare(h, side) for side in range(2)]
    old = (1 << (h-1))-1
    first = old + 1
    full = (1 << (h+1))-1
    for j in range(h-1):
        mask = full ^ (1 << j)
        check(project(arms[0], mask) == project(arms[1], mask), "ordinary cancellation")
    check(project(arms[0], old) == project(arms[1], old), "unchanged cells")
    for bit in (first, first*2):
        a, b = (wins(rows, old + bit) for rows in arms)
        check(project(a, old) != project(b, old), "missing face")
        for j in range(h-1):
            mask = (old + bit) ^ (1 << j)
            check(project(a, mask) == project(b, mask), "winner marginals")
    roots = [optimum(h+1, rows, h) for rows in arms]
    best = common(*arms, h+1, h)
    check(roots[0] == roots[1] and max(roots[0]) == first*2 and best < first*4,
          "different policies")
    return dict(q=roots[0], shared=best)


def wide(h, short, seeds):
    arms = [lift(s, h, short) for s in seeds]
    width = h+2
    full = (1 << width)-1
    expected = [max(SEED_Q[s]) << (h-2) for s in seeds]
    for side in arms:
        check(len(side) == len(set(side)) == 1 << (h+1), "population")
    for a, b in combinations(arms, 2):
        check({x ^ y for x, y in zip(a, b, strict=True)} == {0, 1}, "one changed test")
        for j in range(h):
            mask = full ^ (1 << j)
            check(project(a, mask) == project(b, mask), "another batch changes", j)
    primary = (1 << h)-1
    left = (1 << (h-short))-1
    right = primary ^ left
    signatures = [wins(z, primary) for z in arms]
    # Every permitted projection omits one index in each parity group.
    # For PAIR, dropping just one index in the first group suffices.
    for i in range(h-short):
        for j in range(h-short, h):
            mask = primary ^ (1 << i)
            if seeds == TRIPLE:
                mask ^= 1 << j
            check(all(project(s, mask) == project(signatures[0], mask) for s in signatures),
                  "unequal reported winners")
    check(len({tuple(sorted(s)) for s in signatures}) == len(arms), "repeated winner set")
    check(all(len(s) == 1 << (h-2) for s in signatures), "winner count")
    check(left & right == 0 and left | right == primary, "group masks")
    roots = [optimum(width, z, h) for z in arms]
    check([max(q) for q in roots] == expected, "optima")
    result = dict(h=h, short=short, q=roots)
    if seeds == TRIPLE:
        result["shared"] = common(arms[0], arms[1], width, h)
        check(result["shared"] < sum(expected[:2]), "common optimal policy")
    return result


def facts():
    for mask, q in SEED_Q.items():
        check(optimum(4, lift(mask, 2), 2) == q, "base opening", mask)
    return dict(
        one_spare={str(h): thin(h) for h in range(2, 9)},
        two_spares_value=[wide(h, 1, PAIR) for h in range(2, 9)],
        two_spares_policy=[wide(h, b, TRIPLE) for h in range(2, 9) for b in range(1, h//2+1)],
    )


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--check", action="store_true")
    args = cmd.parse_args()
    text = json.dumps(facts(), sort_keys=True, indent=2) + "\n"
    path = Path(__file__).with_suffix(".json")
    if args.check or path.exists():
        check(path.read_text(encoding="utf8") == text, "different width records")
    else:
        with path.open("x", encoding="utf8") as out:
            out.write(text)
    print("Checked all split sizes at widths h+1 and h+2, budgets two through eight.")
