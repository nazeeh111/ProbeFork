"""Test interpolation across seeds with a changed-doubleton/unchanged-singleton overlap."""

from functools import cache

from . import Pair, differences, parity, require

E = 1 << 7


def _seed(changed_pair, unchanged_pair, unchanged_single):
    rows = []
    for low in range(4):
        for tail, changed, labels in (
            (0, 1, (parity(low),)),
            (changed_pair, 1, (0, 1)),
            (unchanged_pair, 0, (0, 1)),
            (unchanged_single, 0, (0,)),
        ):
            w = (tail << 2) | low
            rows.extend((w | (i * E), w | ((i ^ changed) * E)) for i in labels)
    return rows


def _boundary(one, two):
    changed_pairs, unchanged_singles = set(), set()
    shared = []
    for rows in (one, two):
        sites = {}
        for a, b in rows:
            sites.setdefault(a & (E - 1), []).append((a, b))
        shared.append(
            {
                w: group[0]
                for w, group in sites.items()
                if len(group) == 1 and group[0][0] != group[0][1]
            }
        )
        for w, group in sites.items():
            a, b = group[0]
            if len(group) == 2 and a != b:
                changed_pairs.add(w)
            if len(group) == 1 and a == b:
                unchanged_singles.add(w)
    require(shared[0] == shared[1], "different changed singleton assignments")
    overlap = changed_pairs & unchanged_singles
    require(len(overlap) == 4, "expected an overlap on every low word")
    boundary = list(shared[0].values())
    for w in sorted(changed_pairs | unchanged_singles):
        flip = int(w not in unchanged_singles)
        boundary.extend((w | (i * E), w | ((i ^ flip) * E)) for i in (0, 1))
    return boundary, len(overlap)


def _lift(slices):
    rows = []
    for z, block in enumerate(slices):
        mask = (z << 8) | (parity(z) * E)
        rows.extend((a ^ mask, b ^ mask) for a, b in block)
    return rows


def _optimum(words, width, budget):
    columns = [sum(1 << i for i, x in enumerate(words) if (x >> j) & 1) for j in range(width)]

    @cache
    def solve(live, h):
        if live.bit_count() == 1:
            return 1
        if h == 0:
            return 0
        best = 0
        for col in columns:
            child = live & col
            if child and child != live:
                best = max(best, solve(child, h - 1) + solve(live ^ child, h - 1))
        return best

    return solve((1 << len(words)) - 1, budget)


def _all_batches(rows: list[Pair], width, order):
    arms = list(zip(*rows))
    require(all(len(set(words)) == len(rows) for words in arms), "duplicate full word")
    require(all(a ^ b in (0, E) for a, b in rows), "mixture changed an ordinary column")
    different = 0
    for mask in range(1 << width):
        labeled, profile, named = differences(rows, mask)
        if profile or named or (labeled and mask.bit_count() <= order):
            raise AssertionError(f"mixture projection failed for mask {mask}")
        different += labeled
    return {
        "rows": len(rows),
        "order": order,
        "all_batches": 1 << width,
        "higher_order_labeled_differences": different,
        "optimal_counts": [_optimum(words, width, order + 1) for words in arms],
    }


def _budget_control():
    # Use the six-test seed in paper/named-proof.tex. The same seed can serve
    # on both sides. At z=0 the weight is four away from the boundary.
    seed = [x | (parity(x) << 5) for x in range(4)]
    seed.extend(x | (i << 5) for x in (8, 9, 18, 19, 21, 26, 27, 29) for i in (0, 1))
    seed.extend([30 | 32, 31 | 32])
    t = 8
    z_tests = list(range(6, 6 + t))

    def tests(w):
        if w & 4:
            return [2, 3, *z_tests, 5]
        return [2, 0, 1, 3, *z_tests[:-1]]

    require(all(len(tests(w)) == t + 3 for w in seed), "lifted path budget")
    # The first path reads the whole all-zero tape. The only old site with
    # bit 2 set and bit 3 clear is 21. Its last reading resolves the two names.
    selected = sum(1 << j for j in tests(21))
    require([w for w in seed if w & selected == 21 & selected] == [21], "retained success")
    paid = [sum(j < 6 for j in tests(w)) for w in (21, 0)]
    require(paid == [3, 4], "expected a nonretained path above the seed budget")
    require(len([w for w in seed if w & 7 == 0]) > 1, "truncation should leave a live cell")
    return {
        "seed_budget": 3,
        "lifted_budget": t + 3,
        "retained_path_paid": paid[0],
        "other_path_without_truncation": paid[1],
    }


def inspect_mixture() -> dict:
    one = _seed(7, 15, 31)
    two = _seed(1, 3, 7)
    boundary, overlap = _boundary(one, two)
    full = _lift([one, boundary, boundary, two])
    broken = _lift([one, two, two, two])
    keep = ((1 << 10) - 1) ^ (1 << 8)
    require(differences(broken, keep)[2], "abrupt switch should change the named successes")
    require(not differences(full, keep)[2], "unchanged doubleton repair")
    return {
        "seeds": [_all_batches(rows, 8, 2) for rows in (one, two)],
        "boundary": _all_batches(boundary, 8, 2),
        "overlap_sites": overlap,
        "mixed": _all_batches(full, 10, 4),
        "negative_named_mask_without_boundary": keep,
        "tape_budget_control": _budget_control(),
    }
