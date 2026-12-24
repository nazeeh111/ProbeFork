"""Finite controls for the large-population construction in paper/dense.tex.

The small table uses prescribed address classes and a two-bit signal.
The independence calculation for the full signal map is separate.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

from probefork import Oracle, Table

from . import require
from .example import E, OLD_BITS, ORDER, _column, _pair, _verify, differences
from .labels import parity


def audit_aliases(count: int):
    """Check each triple against each majority, before conditioning on raw bits."""
    r = 1 + (count - 1).bit_length()
    vectors = [1 + 2 * t + ((1 ^ parity(t)) << r) for t in range(count)]
    require(all(parity(c) == 0 for c in vectors), "odd weight")
    words = [
        sum(parity(y & c) << t for t, c in enumerate(vectors))
        for y in range(1 << (r + 1))
    ]
    tests = 0
    for triple in combinations(range(count), 3):
        mask = sum(1 << j for j in triple)
        for t in range(r + 1):
            hist = Counter((word & mask, y >> t & 1) for y, word in enumerate(words))
            require(len(hist) == 16 and len(set(hist.values())) == 1, "alias dependence")
            tests += 1
    # Omitting the parity coordinate makes output zero a copy of the first majority.
    require(vectors[0] & ((1 << r) - 1) == 1, "ineffective negative control")
    return dict(outputs=count, blocks=r + 1, image=len(set(words)), checks=tests)


def local(swap: int, reverse: int):
    """Verify assignments for both orientations of both matched classes."""
    lines = [[], []]
    for c, f in product(range(2), repeat=2):
        dest = lines[f]
        dest.append((c, c, 0, reverse ^ c ^ f))
        for e in (0, 1):
            if not f:
                dest.extend([(c, c, 1, e), (c ^ swap, 1 ^ c ^ swap, 0, e)])
            if f == c:
                dest.append((c ^ swap, 1 ^ c ^ swap, 1, e))
    require(len(set(lines[0] + lines[1])) == 16, "a local assignment is absent")

    def wins(rows, tests):
        proj = [tuple(row[j] for j in tests) for row in rows]
        freq = Counter(proj)
        return [row for row, word in zip(rows, proj, strict=True) if freq[word] == 1]

    paths = []
    for j in range(4):
        for tests in [(j,)] + [(j, k) for k in range(4) if k != j]:
            require(not wins(lines[0], tests), "success with f = 0")
            if set(tests) == {2, 3}:
                continue
            for w in wins(lines[1], tests):
                first = next(k for k in tests if k <= 1)
                i = first ^ 1 ^ swap ^ reverse
                if 3 in tests or len(tests) == 1:
                    require(i == w[3], "incorrect label")
                if len(tests) == 1:
                    require(w[first] == 1 ^ i ^ reverse, "wrong single-test bit")
                paths.append(((i, w[first]), w, tests))
    collisions = 0
    for (s, w, a), (t, v, b) in combinations(paths, 2):
        if s == t and v != w:
            collisions += 1
            # Two paths for such distinct rows cannot diverge in one tree.
            require(all(w[j] == v[j] for j in set(a) & set(b)), "assignment collision")
    return dict(swapped=swap, reversed=reverse, paths=len(paths), collisions=collisions)


def _site(a, b, p, h, y=0, markers=0):
    return a | (b << 2) | (p << 4) | (h << 7) | (y << 8) | (markers << 10)


def population():
    """Take d=2, q=3. The two matched edges differ in which address is preferred."""
    rows, sites, anchors, prefixes = [], set(), set(), set()
    for x, p in product(range(4), range(8)):
        rows.append(_pair(_site(x, x, p, 0), parity(x) ^ parity(p), True))
        c = x & 1
        f = parity(x) ^ parity(p) ^ c
        a, b = (x, x ^ 1) if x < 2 else (x ^ 1, x)
        if f == 0:
            sites.add(_site(x, x, p, 1))
            sites.add(_site(a, b, p, 0))
        if f == c:
            sites.add(_site(a, b, p, 1))
    rows.extend(_pair(w, e, True) for w in sorted(sites) for e in (0, 1))
    for x, y, v, e in product([2, 3], range(4), range(2), range(2)):
        a, b = (x, y) if e == 0 else (y, x)
        p = (y >> 1) | (v << 2)
        shift = 3 * (y & 1)
        rows.append(_pair(_site(a, b, p, 0, y, 7 << shift), e, False))
        anchors.add((a, b, p, shift))
        prefixes.add(p & 3)
    repairs = []
    for w in sorted(sites):
        if (w >> 4) & 3 in prefixes and w ^ 64 not in sites:
            repairs.extend(_pair(w ^ 64, e, True) for e in (0, 1))
    for a, b, p, shift in sorted(anchors):
        for markers, changed in [(1, True), (3, False)]:
            w = _site(a, b, p, 0, 0, markers << shift)
            repairs.extend(_pair(w, e, changed) for e in (0, 1))
    return rows, repairs


def strategy(words):
    paths = Counter()
    for w in words:
        i = w >> OLD_BITS
        x = (w >> (i * 2)) & 3
        p, y = (w >> 4) & 7, (w >> 8) & 3
        paths[x, i, p if x < 2 else (y | (p & 4))] += 1
    return [sum(k[0] == x and n == 1 for k, n in paths.items()) for x in range(4)]


def solve(words):
    columns = tuple(_column(words, 1 << j) for j in range(OLD_BITS + 1))
    oracle = Oracle(Table(len(words), columns))
    forced = [v.solved for v in oracle.q(ORDER + 1)]
    exact = oracle.value(ORDER + 1).solved
    require(max(forced) == exact >= sum(strategy(words)), "inconsistent scores")
    return dict(strategy=strategy(words), optimum=exact, forced=forced)


def evidence():
    rows, repairs = population()
    base = [strategy(words) for words in zip(*rows)]
    require(base == [[8, 8, 12, 12], [0, 0, 12, 12]], "base strategy")
    full = rows + repairs
    broken = [(full[0][0], full[0][0])] + full[1:]
    require(differences(broken, E)[0], "corrupted label escaped detection")
    return dict(
        alias_checks=[audit_aliases(n) for n in [7, 8, 10, 15, 16, 17]],
        edges=[local(swap, rev) for swap, rev in product(range(2), repeat=2)],
        order=ORDER,
        base_rows=len(rows),
        base_strategy=base,
        corrected_rows=len(full),
        matches=_verify(full),
        corrected_scores=[solve(words) for words in zip(*full)],
    )


if __name__ == "__main__":
    result = json.dumps(evidence(), sort_keys=True, indent=2) + "\n"
    saved = Path(__file__).with_name("large.json")
    print(result, end="")
    require(result == saved.read_text(encoding="utf8"), "large.json is stale")
