"""Cross-check the exported seeds, compact cube examples and finite caps."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import re

from probefork import BatchDecoder, BatchMargins, Oracle, Table, clarification_tables
from tools.batchcheck import onebit, threshold
from tools.batchcheck import scalar as reference_scalar

HERE = Path(__file__).resolve().parent
SOURCE = (HERE / "BatchSeeds.lean").read_text()


def require(ok, *message):
    if not ok:
        raise ValueError(*message)


def constants(declaration, source=SOURCE):
    raw = re.search(r"^def " + declaration + r"[^\n]*?\[([^\]]+)\]$", source, re.M)
    require(raw, "seed input", declaration)
    return raw.group(1).split(",")


def seeds():
    counts = {"settings": 0, "decoded": 0}
    for which, offsets in (("four", "alternatives"), ("two", "replacements")):
        columns = constants(which)
        if which == "four":
            words = [threshold.panel(3, d, 1) for d in threshold.CHOICES]
            expected = threshold.BASE_ROOTS
        else:
            words = onebit.SEED
            expected = onebit.BASE
        for i, (mask, rows, roots) in enumerate(
            zip(constants(offsets), words, expected, strict=True)
        ):
            t = Table(len(rows), tuple(int(mask if x == "e" else x) for x in columns))
            require(len(t.blocks) == t.n and t.m == 6, "invalid fixture", which, i)
            actual = tuple(sum(x << j for j, x in enumerate(row)) for row in t.rows())
            require(actual == tuple(rows), "wrong Lean mask", which, i)
            if which == "four":
                require(t == clarification_tables()[i], "shipping fixture", i)
            reference = Oracle(t).q(3)
            require(tuple(v.solved for v in reference) == tuple(roots), "forced count", which, i)
            for r in range(3):
                report, bits = BatchMargins.collect(t, 3, resolution=r)
                controller = BatchDecoder(report).policy(bits)
                require(tuple(controller.q().values()) == reference, "action values", which, i, r)
                counts["decoded"] += 1
            counts["settings"] += 1
    return counts


def extend(seed, extra, forced):
    """Expand in Lean's order, prepending one new share at a time."""
    words = tuple(i for i in range(32) if seed >> i & 1)
    for depth, group in enumerate(reversed(extra)):
        source = depth + (1 if group else 2)
        words = tuple(2 * (w ^ (z << source)) + z for w in words for z in range(2))
        # Either share permits an optimal continuation. Other openings double.
        best = max(forced)
        forced = (2 * best, *(2 * (best if j == source else v) for j, v in enumerate(forced)))
    return words, forced


def scalar():
    """Compare split and grouped constructions, full planner and decoder."""
    raw = (HERE / "BatchScalar.lean").read_text()
    masks = [int(m, 0) for m in constants("masks", raw)]
    require(tuple(masks) == reference_scalar.SEEDS, "scalar support masks")
    roots = reference_scalar.ROOTS
    targets = reference_scalar.WINNERS
    result = Counter()
    for depth in range(4):
        h = depth + 3
        primary = (1 << h) - 1
        for extra in product((False, True), repeat=depth):
            left = (3 << depth) + sum(int(b) << i for i, b in enumerate(extra))
            right = primary ^ left
            u = 1 << depth
            words, winners = [], []
            for d, (seed, forced, target) in enumerate(zip(masks, roots, targets, strict=True)):
                arm, expected = extend(seed, extra, forced)
                require(len(set(arm)) == len(arm) == 16 << depth, "distinct names")
                # Align with the separate direct construction, ordered u, v shares,
                # q shares, and both auxiliary bits. The labels of names can differ.
                order = (depth, *(j for j in range(depth) if extra[j]), depth + 1,
                         *(j for j in range(depth) if not extra[j]), depth + 2, h, h + 1)
                grouped = {sum(((w >> j) & 1) << i for i, j in enumerate(order)) for w in arm}
                support = set(reference_scalar.rows(left.bit_count(), right.bit_count(), d))
                require(grouped == support, "split or direct support", extra, d)
                singles = {x for x in range(1 << h)
                           if ((x & left).bit_count() % 2, (x & right).bit_count() % 2) == target}
                cells = Counter(w & primary for w in arm)
                require({w for w, n in cells.items() if n == 1} == singles, "group parities")
                words.append(arm)
                winners.append(singles)
                columns = tuple(sum(((w >> j) & 1) << i for i, w in enumerate(arm))
                                for j in range(h + 2))
                t = Table(len(arm), columns)
                values = Oracle(t).q(h)
                require(tuple(v.solved for v in values) == expected, "scalar openings", extra, d)
                require(max(values).solved == (4 - d) << depth, "scalar optimum", extra, d)
                result["settings"] += 1
                for r in range(h):
                    msg, bits = BatchMargins.collect(t, h, resolution=r)
                    policy = BatchDecoder(msg).policy(bits)
                    require(tuple(policy.q().values()) == values, "scalar policy", extra, d, r)
                    result["decoded"] += 1
            for arm, other in combinations(words, 2):
                require({x ^ y for x, y in zip(arm, other, strict=True)} == {0, u},
                        "only u changes")
            for mask in range(1 << (h + 2)):
                if mask & primary != primary:
                    require(len({tuple(sorted(w & mask for w in arm)) for arm in words}) == 1,
                            "unequal public projection", extra, mask)
                    result["other_projections"] += 1
            for mask in range(1 << h):
                shared = mask & left != left and mask & right != right
                histograms = {tuple(sorted(w & mask for w in arm)) for arm in winners}
                require((len(histograms) == 1) == shared, "winner projection", extra, mask)
                result["shared_margins"] += int(shared)
            result["families"] += 1
    return dict(result)


def compact(n, mask, d):
    """Auxiliary labels 0, 1, 2 occupy parity halves. Label 3 is unchanged."""
    rows = []
    for tag in range(3):
        for y in range(1 << (n-1)):
            bit = (y.bit_count() + int(tag >= d)) % 2
            rows.append((tag << n) + (y << 1) + bit)
    for word in range(1 << n):
        if (word & mask).bit_count() % 2:
            rows.append((3 << n) + word)
    return rows


def panel_checks():
    totals = Counter()
    for n in range(2, 7):
        primary = (1 << n)-1
        for s in range(1, primary):
            arms = [compact(n, s, d) for d in range(4)]
            totals["families"] += 1
            size = 2 << n
            require(all(len(a) == len(set(a)) == size for a in arms), "response support")
            for a, b in combinations(arms, 2):
                require({x ^ y for x, y in zip(a, b, strict=True)} == {0, 1}, "changed column")
                for j in range(n):
                    require(sorted(x & ~(1 << j) for x in a) ==
                            sorted(x & ~(1 << j) for x in b), "other projections")
                    totals["other_projections"] += 1
            projections = [Counter(x & primary for x in a) for a in arms]
            wins = tuple(tuple(x for x, c in p.items() if c == 1) for p in projections)
            require(all(len(g) == 1 << (n-2) for g in wins), "number of winners")
            require(len(set().union(*wins)) == 1 << n, "singleton partition")
            for mask in range(1 << n):
                if mask & s == s or mask & (primary ^ s) == primary ^ s:
                    continue
                marginal = {tuple(sorted(x & mask for x in g)) for g in wins}
                require(len(marginal) == 1, "a reported mask separates two settings")
                totals["margins"] += 1
            yields = {tuple(tuple(sorted(x & ~(1 << j) for x in g))
                            for j in range(n)) for g in wins}
            require(len(yields) == 4, "not all yields distinct")
    return dict(totals)


def cap_checks():
    """Group all 4^8 tables with cell cap three by face sums and total winners."""
    edges = tuple((x, x | (1 << j)) for j in range(3) for x in range(8) if not x & (1 << j))
    bins = {}
    labels = Counter()
    unproductive = 0
    for row in product(range(4), repeat=8):
        key = bytes([row.count(1), *(row[x]+row[y] for x, y in edges)])
        bins[key] = bins.get(key, 0) + 1
    for key, count in bins.items():
        if key[0]:
            require(count <= 2, "three active completions", key)
            labels[f"positive_{count}"] += 1
        else:
            unproductive = max(unproductive, count)
    require(unproductive == 2, "unexpected cap-three zero-winner count")
    return dict(tables=4**8, summaries=len(bins), **labels, zero_max=unproductive)


def run():
    return dict(seeds=seeds(), scalar=scalar(), compact=panel_checks(), cap=cap_checks())


if __name__ == "__main__":
    record = run()
    require(record == json.loads((HERE / "controls.json").read_bytes()), "evidence changed")
    print(json.dumps(record, sort_keys=True))
