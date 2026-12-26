"""Verify all small witness families, including true ties and modular obstructions."""

import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from probefork import UnknownOracle
from . import add, doubling, missing, residual, split, symmetric


def require(value, details):
    if not value:
        raise ValueError(details)


def matched(tables, k):
    n, width = tables[0].n, tables[0].m
    require(all(t.n == n and t.columns[:-1] == tables[0].columns[:-1]
                for t in tables), "different ordinary readings")
    checked = 0
    for size in range(min(k, width)):
        for ordinary in combinations(range(width-1), size):
            # Ordinary reading histograms already agree. Compare the part
            # at e=1, which suffices for equality of the entire distribution.
            counts = None
            for t in tables:
                histogram = Counter(tuple((t.columns[j] >> i) & 1 for j in ordinary)
                                    for i in range(n) if (t.columns[-1] >> i) & 1)
                require(counts is None or counts == histogram, (ordinary, "batch law"))
                counts = histogram
            checked += 1
    return checked


def signature(tables, indices, tag=None):
    """Return the actual pairs of counts after the specified fixed purchases."""
    cells = {}
    for z, t in enumerate(tables):
        for name in range(t.n):
            if tag is not None and any(t.read(name, j) != bit for j, bit in tag.items()):
                continue
            key = tuple(t.read(name, j) for j in indices)
            cells.setdefault(key, []).append(name)
    return {key: (len(cell), len(set(cell))) for key, cell in cells.items()}


def evaluate(tables, k, depth=None):
    """Compute public wins and min/max perturbation on all trees, including stops."""
    n, settings = tables[0].n, len(tables)
    columns = [sum(t.columns[j] << (i*n) for i, t in enumerate(tables))
               for j in range(tables[0].m)]
    mask = (1 << n)-1
    full = (1 << (settings*n))-1

    @cache
    def rec(ids, left):
        count = ids.bit_count()
        union = 0
        for z in range(settings):
            union |= (ids >> (z*n)) & mask
        win = count if union.bit_count() == 1 else 0
        if settings == 2:
            change = int(count == 1)
        else:
            change = {1: 1, settings-1: -1}.get(count % settings, 0)
        low = high = change
        if left:
            for c in columns:
                yes = c & ids
                if 0 < yes < ids:
                    x, y, z = rec(yes, left-1)
                    a, b, d = rec(ids ^ yes, left-1)
                    win = max(win, x+a)
                    low, high = min(low, y+b), max(high, z+d)
        return win, low, high

    if depth is None:
        depth = k+1+(settings > 2)
    require(rec(full, k+(settings > 2))[1:] == (0, 0), "shallow correction detected")
    best, low, high = rec(full, depth)
    require(UnknownOracle(tables, target="specimen").value(depth).solved == best,
            "public oracle disagreement")
    states = rec.cache_info().currsize
    rec.cache_clear()
    return best, low, high, states


def compare(tables, k, copies):
    """Evaluate both k+1-step trees directly in every world."""
    m = len(tables)
    n = tables[0].n
    a, b, p, q, e = range(k-1, k+4)
    leaves = [{}, {}]
    for t in tables:
        for i in range(n):
            tag = tuple(t.read(i, bit) for bit in range(k-1))
            reading = t.read(i, e)
            original = reading ^ (sum(tag) % 2)
            group = t.read(i, a)
            keys = ((tag, reading, t.read(i, q if original else p)),
                    (tag, group, t.read(i, e if group else b)))
            for leaf, key in zip(leaves, keys, strict=True):
                leaf.setdefault(key, []).append(i)
    counts = [Counter(len(x) for x in leaf.values() if len(set(x)) == 1) for leaf in leaves]
    extra = m-2*copies
    actual = {m: 1 << (k-1)}
    if extra:
        actual[extra] = 1 << (k-1)
    require(counts == [{m-copies: 1 << k}, actual], "different partial wins")
    best, low, high, states = evaluate(tables, k, k+1)
    require((best, low, high) == ((m-copies)*(1 << k), 0, 0), "intermediate kernel")
    return best, states


def verify():
    counts = Counter()
    records = []
    for k in (1, 2, 3):
        zero = dict.fromkeys(range(k), 0)
        for n in range(2, 7):
            for m in range(n, 2*n+1):
                tables = symmetric(k, m, n)
                counts["batches"] += matched(tables, k)
                require(signature(tables, (k,), zero) == {(0,): (m, n), (1,): (m, n)},
                        "two-setting ambiguity split")
                counts["symmetric"] += 1

        for settings in range(2, 10):
            for copies in range(1, settings):
                for n in (1, 3):
                    tables = split(k, settings, copies, n)
                    counts["batches"] += matched(tables, k)
                    sig = signature(tables, (k,), zero)
                    require(sig == {(1,): (copies*n, n), (0,): ((settings-copies)*n, n)},
                            "complementary cells")
                    counts["complement"] += 1
            if settings == 2:
                tables = split(k, 2, 1)
                win, low, high, states = evaluate(tables, k)
                require(win == high == 2*tables[0].n and low == 0, "hidden singleton")
                counts["states"] += states
                counts["lower"] += 1
                continue

            for n in range(2, 7):
                for d in range(1, n):
                    tables = missing(k, settings, d, n)
                    sig = signature(tables, (k,), zero)
                    counts["batches"] += matched(tables, k)
                    require(sig[(1,)] == (settings*n-d, n) and
                            sig[(0,)] == ((settings+1, 2) if d == 1 else (d, d)),
                            "deficit split")
                    counts["deficit"] += 1

            for s in range(2, 2*settings+1):
                a, b = (s, 2), (settings+1, 2)
                tables = add(k, settings, a, b)
                sig = signature(tables, (k,), {**zero, k+1: 1})
                require(sig == {(0,): a, (1,): b}, "cell addition")
                counts["batches"] += matched(tables, k)
                counts["additions"] += 1
                if a == b:
                    win, low, high, states = evaluate(tables, k)
                    # The two residues of one together give 2 instead of at most zero.
                    require(win == 0 and high-low >= 2, "hidden residues")
                    counts["states"] += states
                    counts["lower"] += 1

            for s in range(1, settings//2+1):
                tables = doubling(k, settings, s)
                counts["batches"] += matched(tables, k)
                tags = tuple(range(k-1))
                e = k+3
                left = signature(tables, (*tags, e, k-1, k))
                right = signature(tables, (*tags, e, k+1, k+2))
                wins = [Counter(m for m, n in groups.values() if n == 1)
                        for groups in (left, right)]
                require(wins == [{s: 1 << k}, {2*s: 1 << (k-1)}], "wrong wins")
                score, _, _, states = evaluate(tables, k)
                require(score == s*(1 << k), "better adaptive strategy")
                counts["states"] += states
                counts["doubling"] += 1
                raw = json.dumps([t.columns for t in tables], separators=(",", ":")).encode()
                records.append(dict(k=k, settings=settings, copies=s, wins=score,
                                    table_sha256=sha256(raw).hexdigest()))
                witness = residual(k, settings, s)
                counts["batches"] += matched(witness, k)
                wins, states = compare(witness, k, s)
                counts["residual"] += 1
                counts["states"] += states
                records[-1]["intermediate_wins"] = wins
    return dict(counts=counts, doubling=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    result = verify()
    if args.print:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        require(result == json.loads(Path(__file__).with_name("cases.json").read_bytes()),
                "witness receipt changed")
        print(dict(result["counts"]))
