"""A single sensor forces a sharp loss from assuming the reader knows its setting."""

from __future__ import annotations

import argparse
from functools import cache
import json

from .inputs import HERE, compare, require
from .planner import optimal


def union(h, aligned=2):
    """Rows in the order 2*x+p. The last three test indices are alternatives."""
    if type(h) is not int or type(aligned) is not int or aligned not in (2, 4):
        raise ValueError("integer h and either two or four aligned names required")
    if not (3 + (aligned == 4)) <= h <= 14:
        raise ValueError(
            "explicit rows use 3 to 14 purchases, at least 4 with four aligned"
        )
    v = (1 << (h - 1)) - 1
    for x in range(v + 1):
        for p in (0, 1):
            a = v if (x, p) == (0, 1) else x
            b = v if (x, p) == (0, 0) else x
            q = int(x not in (0, v) and (x % 2) != p)
            common = tuple(a >> j & 1 for j in range(h - 1))
            common += tuple(b >> j & 1 for j in range(h - 1))
            if aligned == 4:
                common += (q if x != 2 else 0, int((x, p) in ((2, 0), (3, 1))))
            else:
                common += (q,)
            yield (*common, p, p ^ int(2 * x >= aligned), x % 2)


def family(h, aligned=2, device="circuit"):
    """Shared hardware with a base, two offered sensors and a control."""
    from probefork import Table
    from probefork.realize import realize

    if device not in ("circuit", "grating") or type(h) is not int or h > 7:
        raise ValueError("use circuit or grating, with at most seven purchases")
    data = tuple(union(h, aligned))
    columns = tuple(
        sum(v << j for j, v in enumerate(col)) for col in zip(*data, strict=True)
    )
    return realize(Table(len(data), columns), device)


def pack(row):
    return sum(x << j for j, x in enumerate(row))


def arms(h, d):
    data = tuple(union(h, d))
    return tuple(tuple(pack((*r[:-3], r[i])) for r in data) for i in (-3, -2))


def frontier(sets, width, h):
    """Exact undominated (specimen, assisted, cost) triples, including stopping."""
    n = len(sets[0])
    all_names = (1 << n) - 1
    columns = tuple(
        tuple(sum(((w >> j) & 1) << i for i, w in enumerate(t)) for t in sets)
        for j in range(width)
    )

    @cache
    def visit(left, right, depth):
        mass = left.bit_count() + right.bit_count()
        aided = int(left.bit_count() == 1) + int(right.bit_count() == 1)
        public = mass if (left | right).bit_count() == 1 else 0
        best = {(public, aided): 0}
        if depth and mass > public:
            for mask_a, mask_b in columns:
                a, b = left & mask_a, right & mask_b
                if (not a and not b) or (a == left and b == right):
                    continue
                yes = visit(a, b, depth - 1)
                no = visit(left ^ a, right ^ b, depth - 1)
                for p, q, c in yes:
                    for u, v, z in no:
                        key = p + u, q + v
                        cost = c + z + mass
                        best[key] = min(best.get(key, cost), cost)
        result = []
        for x, y in sorted(best, reverse=True):
            if not result or y > result[-1][1]:
                result.append((x, y, best[x, y]))
        return tuple(result)

    values = visit(all_names, all_names, h)
    visit.cache_clear()
    return values


def public_sequence(row, h, aligned):
    """Read a, then choose an ordinary finisher or stop."""
    sequence = list(range(h - 1))
    a = pack(row[: h - 1])
    if a:
        if a == (1 << (h - 1)) - 1:
            sequence.append(h - 1)
        elif aligned == 4 and a == 2:
            sequence.append(2 * h - 1)
        else:
            sequence.append(2 * h - 2)
    return sequence


def assisted_sequence(row, h):
    """Read the changed test, then the full a or b block."""
    start = row[-1] * (h - 1)
    return [len(row) - 1, *range(start, start + h - 1)]


def execute(sets, width, h, aligned):
    """Check actions use only prior answers and terminal prices cover every world."""
    n = len(sets[0])
    counts = []
    for mode in ("assisted", "specimen"):
        leaves = {}
        choices = {}
        for s, t in enumerate(sets):
            for i, w in enumerate(t):
                row = tuple(w >> k & 1 for k in range(width))
                path = ()
                plan = (
                    assisted_sequence(row, h)
                    if mode == "assisted"
                    else public_sequence(row, h, aligned)
                )
                for j in [*plan, None]:
                    require(choices.setdefault(path, j) == j, "nonpublic decision")
                    if j is None:
                        break
                    require(j not in dict(path) and len(path) < h, "overspent")
                    path += ((j, row[j]),)
                leaves.setdefault(path, []).append((s, i))
        total = assisted = public = cost = 0
        for hist, leaf in leaves.items():
            total += len(leaf)
            public += len(leaf) if len({i for _, i in leaf}) == 1 else 0
            assisted += sum(sum(t == s for t, _ in leaf) == 1 for s in (0, 1))
            cost += len(leaf) * len(hist)
        require(total == 2 * n, "lost mass")
        counts.append((public, assisted, cost))
    require(
        counts
        == [(2 * aligned, 2 * n, 2 * n * h), (2 * n - 4, 2 * n - 4, 2 * n * h - 2)],
        "strategy disagreement",
        h,
        aligned,
        counts,
    )
    return counts


def hardware(h, aligned, device):
    """Compare all archived positions to a separate field or netlist simulator."""
    example = family(h, aligned, device)
    slots = tuple(union(h, aligned))
    expected = {
        "base": [list(r[:-3]) for r in slots],
        **{
            a: [[*r[:-3], r[k]] for r in slots]
            for k, a in zip((-3, -2, -1), ("left", "right", "control"), strict=True)
        },
    }
    if device == "circuit":
        from tools.verilog_replay import replay_family

        actual = replay_family(example.as_dict())
    else:
        from tools.optical_replay import replay

        actual = {a: replay(getattr(example, a).as_dict()) for a in expected}
    require(actual == expected, "device mismatch", h, aligned, device)
    return sum(len(r) for tab in actual.values() for r in tab)


def check(h, d):
    pair = arms(h, d)
    m, n = 2 * h + (d == 4), 1 << h
    trials = execute(pair, m, h, d)
    vals = optimal(pair, m, h)
    require(
        vals["assisted"] == 2 * n and vals["assisted_cost"] == 2 * n * h, "assisted"
    )
    require(vals["specimen"] == vals["full_specimen"] == 2 * n - 4, "public ceiling")
    require(vals["specimen_cost"] == 2 * n * h - 2, "public price")
    for key in ("high", "low", "cheap_high", "cheap_low"):
        require(vals[key] == 2 * d, "transfer score", key)
    corners = frontier(pair, m, h)
    require([corners[-1], corners[0]] == trials, "dominant endpoints")
    for x, y, _ in corners:
        score = 2 * x + (n - d - 2) * y
        bound = (n - d) * (2 * n - 4)
        require(score <= bound, "unexpected weighted advantage")
        require((score == bound) == (x == 2 * n - 4 or y == 2 * n), "threshold ties")
    return dict(budget=h, aligned=d, words=n, width=m, prices=vals, frontier=corners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("circuit", "grating", "both"))
    parser.add_argument(
        "--print", action="store_true", help="emit the selected evidence"
    )
    parser.add_argument("--example", type=int, help="budget of one physical case")
    parser.add_argument("--aligned", type=int, default=2, choices=(2, 4))
    args = parser.parse_args()
    if args.example is not None:
        if args.device == "both":
            parser.error("choose one device for an example")
        print(
            json.dumps(
                family(args.example, args.aligned, args.device or "circuit").as_dict()
            )
        )
        return
    devices = ("circuit", "grating") if args.device == "both" else (args.device,)
    results = []
    for h in range(3, 7):
        for d in (2,) if h == 3 else (2, 4):
            record = check(h, d)
            expected = (1 << h) * (4 * record["width"] - 1)
            for device in devices:
                if device:
                    require(hardware(h, d, device) == expected, "measurement count")
            record["archived_positions_per_device"] = expected
            results.append(record)
    if args.print:
        print(json.dumps(results, sort_keys=True, indent=2))
    else:
        compare(HERE / "reader.json", results)
        print(f"Checked {len(results)} optimal transfers and weighted frontiers.")
        if args.device:
            count = sum(t["archived_positions_per_device"] for t in results)
            print(f"Matched {count} readings per device on {', '.join(devices)}.")


if __name__ == "__main__":
    main()
