"""Equal fixed profiles and named diagnoses, with a sharp limiting cost gap."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path

from .direct import Experiment, Line, Table, require, seeds


E = 64
MARK = 128
SITES = (3, 6, 10, 11, 34, 35, 38, 39, 43, 46, 47)
TARGET = (6, 5, 3)
CASES = ((2, 3), (2, 4), (3, 3), (4, 3))


def core():
    """All positions use the zero-based numbering of the 38-name pair."""
    seed = list(seeds())[1]
    rows = []
    for arm, old in enumerate(seed.arms):
        words = list(old)
        words.extend(MARK | E | u for u in (2, 42))
        for u in SITES:
            for z in (0, 1):
                bit = z ^ (arm and u == 47)
                words.append(MARK | u | (bit << 6))
        rows.append(tuple(words))
    return Table("augmented", 2, 8, tuple(rows))


def family(k, d):
    """Use the original e coordinate and k−2 high bits as parity shares."""
    if type(k) is not int or type(d) is not int or k < 2 or d < 3:
        raise ValueError("require order >= 2 and at least three data bits")
    filler = tuple(
        32 | MARK | (e << 6) | (r << 8)
        for r in range(1, 1 << d) for e in range(2)
    )
    arrays = []
    for arm in core().arms:
        words = tuple(
            (word ^ ((tag.bit_count() & 1) << 6)) | (tag << (d + 8))
            for tag in range(1 << (k - 2)) for word in arm + filler
        )
        arrays.append(words)
    return Table(f"k{k}d{d}", k, k + d + 6, tuple(arrays))


def split(rows, j, bit):
    return tuple(tuple(w for w in arm if w >> j & 1 == bit) for arm in rows)


def last(rows, unused):
    """Direct projections for the final raw and revealed choices."""
    n = len(rows[0])
    require(n == len(rows[1]), "unequal groups")
    if n <= 1:
        return 2*n, 2*n, 0, 0
    options = []
    for t in unused:
        options.append(tuple(sum(v == 1 for v in Counter(w >> t & 1 for w in arm).values())
                             for arm in rows))
    raw = max(map(sum, options))
    left, right = map(max, zip(*options, strict=True))
    return raw, left + right, 2*n*bool(raw), n*(bool(left) + bool(right))


def all_prefixes(seed):
    """Explicitly enumerate the two common decisions, including all stops."""
    results = {(None, None, None): (0, 0, 0, 0)}
    for first in range(seed.width):
        unused = [j for j in range(seed.width) if j != first]
        for left, right in product([None] + unused, repeat=2):
            raw = full = 0
            cost = revealed = 2*seed.size
            for bit, second in enumerate((left, right)):
                rows = split(seed.arms, first, bit)
                if second is None:
                    stop = sum(len(arm) == 1 for arm in rows)
                    raw += stop
                    full += stop
                    continue
                cost += sum(map(len, rows))
                revealed += sum(map(len, rows))
                for answer in (0, 1):
                    after = split(rows, second, answer)
                    a, b, ac, bc = last(after, [j for j in unused if j != second])
                    raw += a
                    full += b
                    cost += ac
                    revealed += bc
            results[first, left, right] = raw, full, cost, revealed
    return results


def base_check():
    """Check all finite premises used to extend the fixed matches to every d."""
    seed = list(seeds())[1]
    prefixes = all_prefixes(seed)
    require(len(prefixes) == 344, "prefix count")
    require(max(v[0] for v in prefixes.values()) == 6, "seed raw count")
    require(max(v[1] for v in prefixes.values()) == 6, "seed revealed count")
    winners = [key for key, v in prefixes.items() if v[0] == 6]
    require(winners == [TARGET], winners)
    require(prefixes[TARGET] == (6, 6, 228, 211), prefixes[TARGET])
    prices = sorted(v[3] for v in prefixes.values() if v[1] == 6)
    require(prices == [188, 200, 211], prices)
    direct = Experiment(seed)
    require([direct.known(i)[0] for i in range(2)] == [3, 4], "seed known counts")
    table = core()
    require(table.size == 62 and all(len(set(arm)) == 62 for arm in table.arms), "bad core")
    require(sum(a != b for a, b in zip(*table.arms, strict=True)) == 24, "core changes")
    pair = (32 | MARK, 32 | MARK | E)
    for mask in range(256):
        projected = [Counter(w & mask for w in row) for row in table.arms]
        if mask.bit_count() <= 2:
            require(projected[0] == projected[1], "core reading laws")
        # Adding q filler pairs increments these cells uniformly.
        touched = {w & mask for w in pair}
        counts = [sorted(c[w] for w in touched) for c in projected]
        require(counts[0] == counts[1], ("filler cells", mask, counts))
        for q in (0, 1, 2):
            arms = [arm + q*pair for arm in table.arms]
            laws = [Counter(w & mask for w in arm) for arm in arms]
            require(sorted(laws[0].values()) == sorted(laws[1].values()), ("profile", mask, q))
            ids = [{i for i, w in enumerate(arm) if law[w & mask] == 1}
                   for arm, law in zip(arms, laws, strict=True)]
            require(ids[0] == ids[1], ("identities", mask, q))
            if mask.bit_count() <= 3 and q == 0:
                require(all(i < seed.size for i in ids[0]), ("new singleton", mask))
    sizes = []
    for e, bit in product(range(2), repeat=2):
        second = TARGET[e + 1]
        groups = split(split(table.arms, 6, e), second, bit)
        sizes.append(len(groups[0]))
        final = 1 if e == bit else 4
        menu = last(groups, [j for j in range(8) if j not in (6, second)])
        n = len(groups[0])
        goal = (2, 2, 2*n, 2*n) if e == bit else (1, 1, 2*n, n)
        require(menu == goal, (e, bit, menu))
        winners = tuple(sum(c == 1 for c in Counter(w >> final & 1 for w in arr).values())
                        for arr in groups)
        require(winners == ((1, 1) if e == bit else (0, 1)), (e, bit, winners))
        if e != bit:
            require(all(sum(w >> final & 1 for w in arr) == u
                        for arr, u in zip(groups, (2, 1), strict=True)), "filler kills a success")
    require(sizes == [15, 16, 15, 16], sizes)
    return {"core_subsets": 256, "prefixes": len(prefixes), "preferred": TARGET,
            "perfect_prices": prices, "core_sizes": sizes}


def compare_values(table, solved, scores):
    from probefork import Signal, SignalOracle, Table as Model
    models = [
        Model(table.size, tuple(sum(((word >> j) & 1) << i for i, word in enumerate(arm))
                                for j in range(table.width)))
        for arm in table.arms
    ]
    oracle = SignalOracle(*models, table.order + 1)
    curve = oracle.curve()
    require(len(curve) == 1 and (curve[0].raw, curve[0].gain) == (solved, 0), curve)
    for (channel, x), expected in scores.items():
        result = oracle.value(Signal(x, channel))
        require(expected == (result.solved, result.purchases), (table.name, channel, x))


def order_one(compare=False):
    """A ten-name witness for the smaller extremum at a budget of two."""
    arms = tuple(
        tuple(r | ((p ^ arm) << 3) | (int(p == 1 or r == 1) << 4)
              for p, r in product((0, 1), (0, 3, 5, 6, 1)))
        for arm in (0, 1)
    )
    table = Table("order_one", 1, 5, arms)
    direct = Experiment(table)
    raw = Line(2, 0, 32, 0)
    saving = Line(2, 0, 40, -10)
    edge = Q(4, 5)
    require(direct.intervals("flip") == [(0, 1, raw)], "wrong flip optimum")
    require(direct.intervals("erase") == [(0, edge, raw), (edge, 1, saving)],
            "wrong erasure optimum")
    scores = {}
    for x, channel in product((Q(0), Q(1, 2), edge, Q(9, 10), Q(1)), ("flip", "erase")):
        expected = 30 if x == 1 else 32 if channel == "flip" else min(32, 40 - 10*x)
        got = direct.solve(channel, x).at(x)
        require(got == (2, expected), (x, channel, got))
        scores[channel, x] = got
    if compare:
        compare_values(table, 2, scores)
    return {"names": 10, "successes": 2, "subsets": 32, "threshold": str(edge),
            "histories": direct.history_count, "perfect_cost": 30}


def explicit(k, d, compare=False):
    table = family(k, d)
    copies = 1 << (k - 2)
    n = 60 + (2 << d)
    require(table.size == n*copies, table.name)
    diff = Counter(a ^ b for a, b in zip(*table.arms, strict=True))
    require(diff == Counter({E: 24*copies, 0: (n - 24)*copies}), diff)
    direct = Experiment(table)
    known = [direct.known(i)[0] for i in range(2)]
    require(known[0] <= 3*copies and known[1] == 4*copies, known)
    scores = {}
    maximum = 2*table.size*(k + 1)
    gain = copies*(n - 31)
    solved = 6*copies
    for channel in ("flip", "erase"):
        expected = Line(solved, 0, maximum, -gain if channel == "erase" else 0)
        lines = direct.intervals(channel)
        require(lines == [(0, 1, expected)], (table.name, channel, lines))
        for x in (Q(0), Q(1, 7), Q(1, 2), Q(999, 1000), Q(1)):
            count, cost = direct.solve(channel, x).at(x)
            require(count == solved, (table.name, x, count))
            if x < 1:
                require(cost == expected.at(x)[1], (table.name, channel, x, cost))
            scores[channel, x] = count, cost
    require(scores["erase", 1] == scores["flip", 1], "perfect channels disagree")
    if compare:
        compare_values(table, solved, scores)
    return {
        "names": table.size, "known": known, "successes": solved,
        "flip_cost_below_one": maximum, "erasure_saving_slope": gain,
        "perfect_cost": int(scores["erase", 1][1]),
        "subsets": 1 << table.width, "histories": direct.history_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="also check package optima")
    parser.add_argument("--check", action="store_true", help="compare and match named.json")
    args = parser.parse_args()
    result = {"base": base_check(), "order_one": order_one(args.compare or args.check)}
    for k, d in CASES:
        result[f"k{k}d{d}"] = explicit(k, d, compare=args.compare or args.check)
    text = json.dumps(result, sort_keys=True, indent=2)
    if args.check:
        archive = Path(__file__).with_name("named.json")
        require(json.loads(text) == json.loads(archive.read_text()), "different evidence")
        print("Verified fixed names, profiles, count curves and costs in five examples.")
    else:
        print(text)


if __name__ == "__main__":
    main()
