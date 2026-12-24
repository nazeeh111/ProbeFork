"""Full projections of a small table with prescribed address and payload maps.

This example exercises the row construction and fixed matches. It does not
approximate the limiting law of the hidden label or the asymptotic gap.
"""

from collections import Counter
from itertools import combinations, product

from . import require
from .labels import parity

D, Q = 2, 3
ORDER = D + Q
OLD_BITS = 2 * D + Q + 1 + D * (Q + 1)
E = 1 << OLD_BITS
L = {0, 1}  # one matched edge in direction zero
H = {2, 3}
Pair = tuple[int, int]


def _old(a: int, b: int, p: int, h: int, group=0, markers=0, y=0) -> int:
    ext = (markers | (y << 3)) << (group * (Q + 1))
    return a | (b << D) | (p << (2 * D)) | ((h | (ext << 1)) << (2 * D + Q))


def _pair(w: int, i: int, changed: bool) -> Pair:
    return w + E * (i ^ changed), w + E * i


def _population() -> dict[str, list[Pair]]:
    rows = []
    sites = set()
    for x in range(1 << D):
        for p in range(1 << Q):
            rows.append(_pair(_old(x, x, p, 0), parity(x) ^ parity(p), True))
            if x not in L:
                continue
            f = parity(x) ^ (x & 1) ^ parity(p)
            if f == 0:
                sites.add((x, x, p, 1))
                sites.add((x, x ^ 1, p, 0))
            if f == (x & 1):
                sites.add((x, x ^ 1, p, 1))
    for site in sorted(sites):
        rows.extend(_pair(_old(*site), i, True) for i in range(2))

    prefix = set()
    anchors = set()
    for x, y, v, i in product(sorted(H), range(2), range(2), range(2)):
        # Tiny map with a single auxiliary bit. The majority version of
        # Z needs more input bits and is checked separately.
        a, b = (x, y) if i == 0 else (y, x)
        p = y + 4 * v
        group = x - 2
        prefix.add(y)
        anchors.add((a, b, p, group))
        rows.append(_pair(_old(a, b, p, 0, group, 7, y), i, False))

    result = {"base": rows, "changed": [], "unchanged": [], "completion": []}
    for a, b, p, j in sorted(anchors):
        for markers, name in [(1, "changed"), (3, "unchanged")]:
            site = _old(a, b, p, 0, j, markers)
            result[name].extend(_pair(site, i, name == "changed") for i in range(2))
    for a, b, p, h in sorted(sites):
        adj = a, b, p ^ 4, h
        if (p & 3) in prefix and adj not in sites:
            result["completion"].extend(_pair(_old(*adj), i, True) for i in range(2))
    return result


def _replay_a(rows: list[Pair]) -> dict:
    # Only e and the own address are consulted before branching on L or H.
    leaves = Counter()
    for w, _ in rows:
        i = w >> OLD_BITS
        x = (w >> (D * i)) & 3
        p = (w >> (2 * D)) & 7
        if x in L:
            key = i, x, p
        else:
            group = x - 2
            ext = w >> (2 * D + Q + 1 + group * (Q + 1))
            flag = ext & 1
            val = ((ext >> 3 & 1) << 1) + (p >> 2) if flag else p & 3
            key = i, x, flag, val
        leaves[key] += 1
    counts = [sum(n == 1 for k, n in leaves.items() if k[1] == x) for x in range(1 << D)]
    require(counts == [8, 8, 16, 16], "A strategy on base population")
    return {"per_address": counts, "total": sum(counts)}


def _split(partition: tuple[int, ...], column: int) -> tuple[int, ...]:
    return tuple(
        sorted(piece for cell in partition for piece in (cell & column, cell & ~column) if piece)
    )


def _column(words: tuple[int, ...], bit: int) -> int:
    return sum(1 << i for i, word in enumerate(words) if word & bit)


def _verify(rows: list[Pair]) -> dict:
    a, b = zip(*rows)
    require(len(set(a)) == len(set(b)) == len(rows), "duplicate full word")
    require(all(x ^ y in (0, E) for x, y in rows), "ordinary columns disagree")
    # An old batch separates two sites exactly when it intersects their
    # XOR. Keep one bit per distinct XOR to encode a partition compactly.
    sites = sorted({w & (E - 1) for w in a})
    diffs = sorted({x ^ y for x, y in combinations(sites, 2)})
    # State values are multiplicity and a smallest representative batch.
    states = {0: (1, 0)}
    for j in range(OLD_BITS):
        bit = 1 << j
        separates = sum(1 << i for i, value in enumerate(diffs) if value & bit)
        nxt = states.copy()
        for seen, (mass, mask) in states.items():
            refined = seen | separates
            trial = mask | bit
            prev, best = nxt.get(refined, (0, trial))
            if trial.bit_count() < best.bit_count():
                best = trial
            nxt[refined] = (mass + prev, best)
        states = nxt
    require(sum(m for m, _ in states.values()) == E, "incomplete projection coverage")

    ea, eb = _column(a, E), _column(b, E)
    for _, mask in states.values():
        blocks = {}
        for i, w in enumerate(a):
            key = w & mask
            blocks[key] = blocks.get(key, 0) | (1 << i)
        cells = tuple(blocks.values())
        # Labeled equality needs the individual old cells, before sorting.
        if mask.bit_count() + 1 <= ORDER:
            for cell in cells:
                require(
                    (cell & ea).bit_count() == (cell & eb).bit_count(),
                    "labeled mismatch through required order",
                )
        left, right = (_split(cells, column) for column in (ea, eb))
        require(
            [c for c in left if c.bit_count() == 1] == [c for c in right if c.bit_count() == 1],
            "named singleton mismatch",
        )
        require(
            sorted(c.bit_count() for c in left) == sorted(c.bit_count() for c in right),
            "cell-size profile mismatch",
        )
    return {
        "distinct_old_partitions": len(states),
        "batches_including_e": E,
        "identical_by_row_without_e": E,
    }


def differences(rows: list[Pair], mask: int) -> tuple[bool, bool, bool]:
    """Report labeled, profile and named differences on one raw batch."""
    a, b = zip(*rows)
    ca = Counter(w & mask for w in a)
    cb = Counter(w & mask for w in b)
    return (
        ca != cb,
        sorted(ca.values()) != sorted(cb.values()),
        any((ca[x & mask] == 1) != (cb[y & mask] == 1) for x, y in rows),
    )


def _controls(groups: dict[str, list[Pair]], rows: list[Pair]) -> dict:
    # Removing the parity copies breaks a fixed profile.
    profile_mask = E | 0b1110011
    no_copy = groups["base"] + groups["changed"] + groups["unchanged"]
    require(differences(no_copy, profile_mask)[1], "profile control ineffective")
    require(not differences(rows, profile_mask)[1], "profile repair failed")

    # Fix all old bits except the last two markers in group zero. This
    # can leave R with only a changed doubleton in the same ordinary cell.
    marker_mask = (2 * E - 1) ^ (6 << (2 * D + Q + 1))
    no_anchor = groups["base"] + groups["changed"] + groups["completion"]
    require(differences(no_anchor, marker_mask)[2], "name control ineffective")
    require(not differences(rows, marker_mask)[2], "name repair failed")

    # Change just one P reading back to the other menu's value.
    flip = [(rows[0][0], rows[0][0])] + rows[1:]
    require(differences(flip, E)[0], "label control ineffective")
    require(not differences(rows, E)[0], "label repair failed")
    return {
        "profile_without_parity_completion": profile_mask,
        "named_without_unchanged_doubletons": marker_mask,
        "labeled_one_P_bit_corrupted": E,
    }


def inspect_population() -> dict:
    groups = _population()
    rows = [row for part in groups.values() for row in part]
    return {
        "k": ORDER,
        "width": OLD_BITS + 1,
        "rows": len(rows),
        "row_groups": {name: len(items) for name, items in groups.items()},
        "base_A_strategy": _replay_a(groups["base"]),
        "matches": _verify(rows),
        "negative_batch_masks": _controls(groups, rows),
    }


def raw_recheck() -> int:
    """Bypass merging and compare every batch containing e directly."""
    rows = [row for part in _population().values() for row in part]
    for mask in range(E, 2 * E):
        labeled, profile, named = differences(rows, mask)
        if (labeled and mask.bit_count() <= ORDER) or profile or named:
            raise AssertionError(f"raw projection mismatch at mask {mask}")
    return E
