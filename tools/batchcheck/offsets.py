"""Balanced four-offset families at width h+2, with every other h-batch fixed."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path


def require(condition, *reason):
    if not condition:
        raise ValueError(*reason)


def flags(positions):
    return sum(1 << i for i in positions)


def audit(h):
    F = 1 << (h - 2)
    words = range(1 << h)
    parities = [[w for w in words if w.bit_count() % 2 == p] for p in (0, 1)]
    raw = range(1 << (h + 2))
    cuts = tuple(flags(w for w in raw if w >> j & 1) for j in range(h + 2))
    base = tuple(
        flags(x + (label << h) for label in (1, 2, 3) for x in parities[int(label > d)])
        for d in range(4)
    )

    @lru_cache(maxsize=65536)
    def scalar(mask, left):
        n = mask.bit_count()
        if not left or n <= 1:
            return int(n == 1)
        return max(
            scalar(mask & cut, left - 1) + scalar(mask & ~cut, left - 1)
            for cut in cuts
            if mask & cut and mask & ~cut
        )

    @lru_cache(maxsize=65536)
    def free_edges(extra, unread):
        if not extra:
            return 1 << (unread.bit_count() - 1)
        if unread.bit_count() == 1:
            return 0
        return max(
            free_edges(extra & cuts[j], unread ^ (1 << j))
            + free_edges(extra & ~cuts[j], unread ^ (1 << j))
            for j in range(h)
            if unread >> j & 1
        )

    hist = Counter()
    groups = [[flags(c) for c in combinations(p, F)] for p in parities]
    for evens, odds in product(*groups):
        r = evens | odds
        E = free_edges(r, (1 << h) - 1)
        counts = [scalar(r | arm, h) for arm in base]
        require(counts == [F + E, F, F, F + E], "mismatch", h, r, counts, E)
        hist[E] += 1
    return {
        "h": h,
        "names": 1 << (h + 1),
        "winners": F,
        "families": hist.total(),
        "by_empty_edges": {str(k): v for k, v in sorted(hist.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare to offsets.json")
    args = parser.parse_args()
    report = [audit(h) for h in (3, 4)]
    require([r["families"] for r in report] == [36, 4900], "family count")
    if args.check:
        saved = json.loads(Path(__file__).with_suffix(".json").read_text("utf-8"))
        require(saved == report, "offset receipt")
        print("Verified the scalar identity for 4,936 balanced four-offset families.")
    else:
        print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
