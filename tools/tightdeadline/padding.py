"""Finite controls for the three address classes and exact-size padding.

Run python3 -BS -m tools.tightdeadline.padding from the project root.
The tag calculation optimizes over all binary trees. The three-class
example checks a prescribed policy and fixed observations, separately.
"""

from __future__ import annotations

from collections import Counter
from functools import cache
from itertools import combinations, product
import json
from typing import NamedTuple

from . import require


def parity(n: int) -> int:
    return n.bit_count() & 1


def alias_control():
    """Condition on a single raw input or majority of a three-bit block."""
    # For 5 outputs the construction uses 5 majority blocks. By symmetry
    # within a block it suffices to track the first raw input in each.
    vectors = [1 | (t << 1) | ((1 ^ parity(t)) << 4) for t in range(5)]
    block = Counter((int(x.bit_count() >= 2), x & 1) for x in range(8))
    checks = broken = 0
    for triple in combinations(vectors, 3):
        for j in range(5):
            majority, raw, removed = Counter(), Counter(), Counter()
            for word in range(32):
                b = (word >> j) & 1
                bits = tuple(parity(word & c) for c in triple)
                short = tuple(parity(word & c & 15) for c in triple)
                majority[bits, b] += 1
                for v in (0, 1):
                    raw[bits, v] += block[b, v]
                    removed[short, v] += block[b, v]
            require(len(majority) == 16 and set(majority.values()) == {2}, "majority bias")
            require(len(raw) == 16 and set(raw.values()) == {8}, "raw input bias")
            checks += 1
            broken += len(removed) != 16 or set(removed.values()) != {8}
    require((checks, broken) == (50, 22), "parity-coordinate control")
    return dict(triples_by_block=checks, failures_without_parity=broken)


# Ordinary seed bits in increasing order: a, b, p (three bits each),
# h (one bit), y (two bits), three marker triples, then a lift bit and tags.
V = 1 << 8
SHARE = 1 << 21


class Row(NamedTuple):
    ordinary: int
    e_b: int
    changed: bool


def site(a, b, p, h=0, y=0, markers=0):
    return a | (b << 3) | (p << 6) | (h << 9) | (y << 10) | (markers << 12)


def pair(w, changed=True):
    return [Row(w, 0, changed), Row(w, 1, changed)]


def prefix(w):
    return (w >> 6) & 3


def population():
    """Use L at 0,1, W at 2,3 and J at 4 through 7, with j=0 throughout."""
    base, sites, anchors, prefixes = [], set(), set(), set()
    for x, p in product(range(8), repeat=2):
        base.append(Row(site(x, x, p), parity(x ^ p), True))
        if x >= 4:
            continue
        a, b = (x, x ^ 1) if x < 2 else (x ^ 1, x)
        f = parity(x ^ p) ^ (x & 1)
        if f == 0:
            sites.update([site(x, x, p, 1), site(a, b, p)])
        if f == (x & 1):
            sites.add(site(a, b, p, 1))
    for w in sorted(sites):
        base.extend(pair(w))
    for x, i, v in product(range(2, 8), range(2), range(2)):
        for y in range(4 if x < 4 else 2):
            a, b = (x, y) if i == 0 else (y, x)
            p = (v << 2) | parity(y)
            shift = 3 * (1 + (y & 1)) if x < 4 else 0
            base.append(Row(site(a, b, p, y=y, markers=7 << shift), i, False))
            prefixes.add(p & 3)
            anchors.add((a, b, p, shift))
    completed, guards = [], []
    for w in sorted(sites):
        if prefix(w) in prefixes and (w ^ V) not in sites:
            completed.extend(pair(w ^ V))
    for a, b, p, shift in sorted(anchors):
        for pattern, changed in [(1, True), (3, False)]:
            guards.extend(pair(site(a, b, p, markers=pattern << shift), changed))
    return base, completed, guards, prefixes


def policy(rows, menu_a, lifted=False):
    paths = Counter()
    for w, b, changed in rows:
        z = int(bool(w & SHARE)) if lifted else 0
        i = b ^ (menu_a and changed) ^ z
        x = (w >> (3 * i)) & 7
        p, y = (w >> 6) & 7, (w >> 10) & 3
        if x < 2:
            suffix = (p,)
        elif x < 4:
            suffix = (y, p >> 2)
        elif w & (1 << 12):
            suffix = (1, y & 1, p >> 2)
        else:
            suffix = (0, p & 3)
        paths[z, i, x, suffix] += 1
    return [sum(k[2] == x and n == 1 for k, n in paths.items()) for x in range(8)]


def mixed_pairs(rows):
    """Count opposite-color pairs and detect an interval missing a doubleton."""
    sites = Counter(w for w, _, _ in rows)
    groups = [{w for w, _, c in rows if c == color} for color in (False, True)]
    require(groups[0].isdisjoint(groups[1]), "inconsistent colors")
    # A pair of doubletons already witnesses both colors. For either
    # singleton endpoint look among all same-color doubletons by bitset.
    width = max(sites).bit_length()
    for same, other in (groups, groups[::-1]):
        doubles = [w for w in same if sites[w] == 2]
        full = (1 << len(doubles)) - 1
        ones = [sum(1 << j for j, w in enumerate(doubles) if (w >> bit) & 1)
                for bit in range(width)]
        for x in same:
            if sites[x] == 2:
                continue
            agreement = [mask if (x >> bit) & 1 else full ^ mask
                         for bit, mask in enumerate(ones)]
            for y in other:
                candidates = full
                fixed = ((1 << width) - 1) ^ (x ^ y)
                while fixed and candidates:
                    bit = fixed & -fixed
                    candidates &= agreement[bit.bit_length() - 1]
                    fixed ^= bit
                if not candidates:
                    return 0
    return len(groups[0]) * len(groups[1])


def paired(rows, prefixes):
    """Test the full-word bijection that descends to payload-retaining batches."""
    a = Counter((w, b ^ c) for w, b, c in rows)
    mapped = Counter((w ^ V, b) if prefix(w) in prefixes else (w, 1 - b)
                     for w, b, _ in rows)
    return a == mapped


def sample_profile(rows, lifted, menu_a):
    """Project onto a, p, e and the lift bit if present."""
    mask = 7 | (7 << 6) | (SHARE if lifted else 0)
    cells = Counter((w & mask, b ^ (menu_a and c)) for w, b, c in rows)
    return Counter(cells.values())


def observations(rows, lifted):
    for menu_a in (True, False):
        words = {(w, b ^ (menu_a and c)) for w, b, c in rows}
        require(len(words) == len(rows), "repeated complete word")
    intervals = mixed_pairs(rows)
    require(intervals > 0, "mixed interval")
    # The only contributions to a labeled discrepancy come from P.
    # Verify the full independent cube, its duplicate address tests, and parity.
    size = Counter(w for w, _, _ in rows)
    actual = {(w, b) for w, b, c in rows if c and size[w] == 1}
    cube = {(site(x, x, p) | (z * SHARE), parity(x ^ p) ^ z)
            for x, p in product(range(8), repeat=2) for z in range(2 if lifted else 1)}
    require(actual == cube, "changed singletons differ from parity cube")
    return intervals


def three_classes():
    base, completed, guards, prefixes = population()
    scores = [policy(base, a) for a in (True, False)]
    require(scores == [[8, 8, 12, 12, 16, 16, 16, 16],
                       [0, 0, 12, 12, 16, 16, 16, 16]], "base plan")
    incomplete = base + guards
    require(sample_profile(incomplete, False, True) != sample_profile(incomplete, False, False),
            "missing completion undetected")
    require(not mixed_pairs(base + completed), "missing guards undetected")
    seed = base + completed + guards
    require(paired(seed, prefixes), "seed bijection")
    initial = observations(seed, False)
    lifted = [Row(w | (z * SHARE), b ^ z, c)
              for w, b, c in seed for z in (0, 1)]
    pad = site(4, 4, 3, h=1)
    require(prefix(pad) not in prefixes, "padding inside signal prefixes")
    # One lift bit. Three full tags, then a single pair on a fourth.
    padded = lifted.copy()
    for j in range(4):
        for z in range(2 if j < 3 else 1):
            padded.extend(pair(pad | (z * SHARE) | (1 << (22 + j))))
    require(paired(padded, prefixes), "padded bijection")
    require(sample_profile(padded, True, True) == sample_profile(padded, True, False),
            "discrepant padded profile")
    after = observations(padded, True)
    odd = padded.copy()
    drop = Row(site(4, 0, 0, markers=7), 0, False)
    require(sum(w == drop.ordinary for w, _, _ in padded) == 1, "deletion site")
    odd.remove(drop)
    deleted = observations(odd, True)
    require(sample_profile(odd, True, True) != sample_profile(odd, True, False),
            "odd deletion undetected")
    losses = []
    for a in (True, False):
        old = sum(policy(lifted, a, True))
        require(old == 2 * sum(policy(seed, a)), "strategy lift")
        losses.append(old - sum(policy(padded, a, True)))
    require(losses == [4, 4], "expected two paths spoiled per lift vector")
    require((len(base), len(seed), len(padded)) == (224, 512, 1038), "row counts")
    require((initial, after, deleted) == (23520, 95760, 95361), "mixed-pair totals")
    return dict(base=len(base), base_policy=list(map(sum, scores)), seed=len(seed),
                padded=len(padded), odd=len(odd), mixed_pairs=[initial, after, deleted],
                policy_losses=losses)


def tag_control(full_tags):
    """Optimize on the padding alone with two lift bits and one changed test."""
    # Eight possible bit triples per tag. One final tag can be partial.
    words = [(1 << (3 + j)) | bits for j in range(full_tags + 1) for bits in range(8)]
    masks = [sum(1 << r for r, w in enumerate(words) if (w >> bit) & 1)
             for bit in range(4 + full_tags)]
    full = (1 << (8 * full_tags)) - 1

    @cache
    def solve(rows, left):
        # Maximize full-tag and total successes separately over all continuations.
        if rows.bit_count() == 1:
            return int(bool(rows & full)), 1
        if not left:
            return 0, 0
        best_full = best_total = 0
        for mask in masks:
            one = rows & mask
            if not one or one == rows:
                continue
            f0, t0 = solve(rows ^ one, left - 1)
            f1, t1 = solve(one, left - 1)
            best_full = max(best_full, f0 + f1)
            best_total = max(best_total, t0 + t1)
        return best_full, best_total

    checked = 0
    empty = []
    for k0, subset in product(range(1, 4), range(15)):
        # e is the low bit. Each selected lift setting adds both of its readings.
        partial = sum(3 << (8 * full_tags + 2 * z) for z in range(4) if (subset >> z) & 1)
        main, total = solve(full | partial, 3 + k0)
        bound = 8 * (k0 + 1)
        require(main <= bound and total <= bound + partial.bit_count(), "tag bound")
        if subset == 0:
            empty.append(total)
        checked += 1
    solve.cache_clear()
    require(checked == 45, "partial-tag coverage")
    require(empty == {4: [8, 16, 32], 7: [8, 16, 24]}[full_tags], "tag-only optima")
    return dict(full_tags=full_tags, cases=checked, optima_without_partial=empty)


def evidence():
    return dict(aliases=alias_control(), population=three_classes(),
                tags=[tag_control(n) for n in (4, 7)])


if __name__ == "__main__":
    print(json.dumps(evidence(), indent=2, sort_keys=True))
