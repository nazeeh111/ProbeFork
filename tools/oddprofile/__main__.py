"""Exhaustive odd-support check and repeated-word controls."""

import argparse
from collections import Counter
from itertools import combinations_with_replacement
import json
from pathlib import Path

from . import moments, recover


def direct(words, width):
    """Enumerate cells with no transforms."""
    return tuple(
        sum(v * v for v in Counter(w & mask for w in words).values()) for mask in range(1 << width)
    )


def inspect(words, width):
    data = direct(words, width)
    hist = Counter(words)
    counts = tuple(hist[i] for i in range(1 << width))
    ones = [sum(w >> j & 1 for w in words) for j in range(width)]
    complement = sum((2 * v > len(words)) << j for j, v in enumerate(ones))
    if (
        data != moments(counts)
        or recover(data, ones) != counts
        or recover(data) != tuple(counts[x ^ complement] for x in range(len(counts)))
    ):
        raise ValueError(f"mismatch at {words}")
    return data


def run():
    unique = set()
    supports = 0
    for mask in range(1 << 16):
        if mask.bit_count() % 2:
            words = tuple(i for i in range(16) if mask >> i & 1)
            unique.add(inspect(words, 4))
            supports += 1
    if supports != 32768 or len(unique) != 2048:
        raise AssertionError("incorrect translation classes")
    multisets = 0
    for n in (1, 3, 5, 7, 9):
        for words in combinations_with_replacement(range(8), n):
            inspect(words, 3)
            multisets += 1
    # Existing seven-test witness. Its different optimal counts rule out
    # equivalence under coordinate reversals and any labeling of the rows.
    from probefork import Oracle
    from probefork.realize import seed

    pair = seed("different-starts")
    summary = [
        direct([sum(bit << i for i, bit in enumerate(row)) for row in table.rows()], 7)
        for table in pair
    ]
    opt = [Oracle(t).value(3).solved for t in pair]
    if summary[0] != summary[1] or opt != [3, 4]:
        raise AssertionError("expected the matched even counterexample")
    return dict(
        four_bit_odd_supports=supports,
        summaries=len(unique),
        three_bit_multisets=multisets,
        even_rows=pair[0].n,
        even_scores=opt,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = json.dumps(run(), indent=2, sort_keys=True) + "\n"
    if a.out:
        with a.out.open("x") as out:
            out.write(result)
    elif result != Path(__file__).with_name("checked.json").read_text():
        raise ValueError("different results")
    print(result, end="")
