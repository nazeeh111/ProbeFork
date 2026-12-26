"""Expand small optimal LPs to uniform specimens and run both reset optimizers."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import lcm, prod

from probefork import Table
from probefork.realize import realize
from tools.resetcheck.solver import adaptive, batches

from .__main__ import require, saved, verify


def paths(d, offset):
    """One terminal parent per address. Store the response word and required bits."""
    for address in product((0, 1), repeat=d - 1):
        node, word = 1, 0
        bits = []
        for answer in (*address, 1):
            bit = 1 << (offset + node - 1)
            bits.append(bit)
            word |= answer * bit
            node = 2 * node + answer
        yield word, bits


def population(increments):
    """Place target pairs on nested levels, with simultaneous one-bit blockers."""
    require(all(y >= 0 for y in increments) and any(increments), "invalid target masses")
    width = 3  # Two independent tag bits and the neutral indicator.
    first = next(d for d, y in enumerate(increments, 1) if y)
    levels = [()] * (first - 1)
    for d in range(first, len(increments) + 1):
        levels.append(list(paths(d, width)))
        width += (1 << d) - 1
    masses = [
        Fraction(y, prod(map(len, levels[i:]))) if y else Fraction(0)
        for i, y in enumerate(increments)
    ]
    scale = lcm(*(v.denominator for v in masses))
    targets, blockers = {}, set()
    for i, mass in enumerate(masses):
        if mass:
            for routes in product(*levels[i:]):
                word = sum(w for w, _ in routes)
                require(word not in targets, "nonunique target")
                targets[word] = int(scale * mass)
                for flips in product(*(bits for _, bits in routes)):
                    blockers.add(word ^ sum(flips))
    require(blockers.isdisjoint(targets), "target collides with blocker")
    rows = []
    for tag in range(4):
        for word, copies in targets.items():
            for _ in range(copies):
                rows.extend((word | tag, i, i, 1 - i) for i in (0, 1))
        x = tag.bit_count() % 2
        rows.extend((word | tag, x, 1 - x, 1 - x) for word in sorted(blockers))
        rows.extend((4 | tag, i, i, i) for i in (0, 1))
    # Four tag values, two names per target pair and prior 1/2 on the mixed arm.
    return rows, width, Fraction(4 * scale, len(rows))


def circuit_check(rows, width):
    ordinary = [sum(((w >> j) & 1) << k for k, (w, *_) in enumerate(rows)) for j in range(width)]
    x, y, z = (sum(row[j] << k for k, row in enumerate(rows)) for j in (1, 2, 3))
    control = ordinary[0] ^ ordinary[1]
    a, b = (
        realize(Table(len(rows), (*ordinary, x, later, control)), "circuit") for later in (y, z)
    )
    require(a.left == b.left and a.control == b.control, "common apparatus")


def replay(record):
    b = record["budget"]
    _, ratio = verify(record)
    increments = tuple(map(Fraction, record["increments"]))
    rows, width, unit = population(increments)
    require(
        Counter((word, y) for word, _, y, _ in rows)
        == Counter((word, z) for word, _, _, z in rows),
        "unequal frozen laws",
    )
    if b <= 4:
        circuit_check(rows, width)
    proof, joint, guess = adaptive(rows, width, b)[b]
    fixed = batches(rows, width, b)[b]
    require(proof == ratio * unit and fixed[0][0] == unit, "certificate error", b)
    # Every target varies on B alone. All sensor draws also attain best guessing.
    target_share = 2 * unit * sum(increments)
    accuracy = (1 + target_share * (1 - Fraction(2, 1 << b))) / 2
    require(joint == guess == max(g for _, g in fixed) == accuracy, "guess error", b)
    print(b, len(rows), width, proof, fixed[0][0], guess)


if __name__ == "__main__":
    print("budget  names  ordinary  adaptive  fixed  Bayes")
    for record in saved()[:3]:
        replay(record)
