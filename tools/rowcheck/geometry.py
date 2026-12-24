"""Check the mixed-subcube criterion against every aligned three-bit old table."""

from __future__ import annotations

import json
from collections import Counter
from itertools import permutations, product

from .verify import CASES, check, flags, ids, pack


def representatives():
    """Old test permutations and complements, plus complementing B."""
    transforms = []
    for p in permutations(range(3)):
        order = tuple(sum(1 << p[j] for j in ids(x)) for x in range(8))
        for t in range(8):
            transforms.append(tuple(w ^ t for w in order))
    # 0 absent, 1/2 singleton, 3/4 doubleton. Odd = eA == eB.
    opposite = (0, 2, 1, 4, 3)
    seen = set()
    for kinds in product(range(5), repeat=8):
        if not any(kinds) or kinds in seen:
            continue
        inverted = tuple(opposite[k] for k in kinds)
        orbit = {tuple(s[i] for i in f) for s in (kinds, inverted) for f in transforms}
        seen.update(orbit)
        yield kinds, len(orbit)


def mixed_ok(kinds):
    """All mixed old cells must include doubletons of both colors."""
    for subset in range(8):
        cells = {}
        for x, kind in enumerate(kinds):
            if kind:
                cells.setdefault(x & subset, set()).add(kind)
        for kinds_here in cells.values():
            if kinds_here & {1, 3} and kinds_here & {2, 4} and not {3, 4} <= kinds_here:
                return False
    return True


def census():
    counts = Counter()
    for kinds, size in representatives():
        counts["representatives"] += 1
        test = mixed_ok(kinds)
        singles = [x for x, k in enumerate(kinds) if k in {1, 2}]
        different = [(x, y) for x in singles for y in singles if kinds[x] != kinds[y]]
        if test:
            check(all((x ^ y).bit_count() >= 3 for x, y in different), "opposite singletons")
        for bits in product((0, 1), repeat=len(singles)):
            labels = dict(zip(singles, bits, strict=True))
            a, b = [], []
            for x, kind in enumerate(kinds):
                if not kind:
                    continue
                for e in (0, 1) if kind >= 3 else (labels[x],):
                    a.append(x | (e << 3))
                    b.append(x | ((e ^ int(kind % 2 == 0)) << 3))
            same = all(flags(a, t) == flags(b, t) for t in range(8, 16))
            check(test == same, "mixed cell characterization")
            counts["orientation_checks"] += 1
            counts["ordered_tables"] += size
            if same:
                counts["matched_flags"] += size
                if different:
                    counts["both_singleton_colors"] += size
    check(counts["ordered_tables"] == 7**8 - 1, "incomplete orbit census")
    return dict(counts)


def control():
    """A two-row change invisible to distributions and all affordable subsets."""
    n, budget, columns = CASES["same-rows"]
    old = columns[:-3]
    candidate = columns[-2] ^ ((1 << 12) | (1 << 13))
    a, b, altered = (pack(n, (*old, c)) for c in (*columns[-3:-1], candidate))
    check(sorted(b) == sorted(altered), "altered full distribution")
    mismatches = []
    for subset in range(64):
        original = flags(a, subset)
        after = flags(altered, subset)
        check(flags(b, subset) == original, "original pair")
        if original != after:
            check(subset.bit_count() > budget, "affordable discrepancy")
            mismatches.append(
                {
                    "tests": list(ids(subset)),
                    "lost": list(ids(original & ~after)),
                    "gained": list(ids(after & ~original)),
                }
            )
    check(mismatches == [{"tests": [0, 1, 3, 5], "lost": [12], "gained": [13]}], "weak check")
    return {"replacement": candidate, "mismatches": mismatches}


def audit():
    return {"geometry": census(), "negative_control": control()}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
