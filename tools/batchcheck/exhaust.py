"""Exhaust integer tables on three binary axes and check larger analytic families.

For the box [0,4]^8 consider all nonnegative completions, including those
outside the box. Compare the literal projected singleton indicators with
the decoder, and check the possible numbers of winners and changed axes.
"""

from collections import Counter, defaultdict
from itertools import combinations, product
import json
from pathlib import Path

from probefork.batches import _candidates


def check(ok, *msg):
    if not ok:
        raise ValueError(*msg)


def groups(h, size):
    out = []
    for missing in combinations(range(h), h-size):
        axes = tuple(i for i in range(h) if i not in missing)
        partition = [[] for _ in range(1 << size)]
        for word in range(1 << h):
            z = sum((word >> i & 1) << j for j, i in enumerate(axes))
            partition[z].append(word)
        out.append(partition)
    return out


def margins(row, projection):
    return tuple(tuple(sum(row[i] for i in ids) for ids in g) for g in projection)


def inspect(h, seed_rows):
    faces, slices = groups(h, h-1), groups(h, h-2)
    even = [i for i in range(1 << h) if not i.bit_count() % 2]
    odd = [i for i in range(1 << h) if i.bit_count() % 2]
    data = Counter()
    for row in seed_rows:
        data["tables"] += 1
        # The opposite shifts of the two parity classes generate every
        # completion. Start at the first one inside the box.
        if h == 3 and min(row[i] for i in even) and max(row[i] for i in odd) < 4:
            continue
        data["groups"] += 1
        bins = defaultdict(list)
        here = margins(row, faces)
        for offset in range(-min(row[i] for i in even), min(row[i] for i in odd)+1):
            point = tuple(n + (-offset if i.bit_count() % 2 else offset) for i, n in enumerate(row))
            flags = tuple(int(z == 1) for z in point)
            bins[margins(flags, slices)].append(flags)
            data["solutions"] += 1
        for tag, items in bins.items():
            flags = tuple(dict.fromkeys(items))
            check(flags == _candidates(here, tag), "decoder", h, row, tag)
            data["summaries"] += 1
            if len(flags) == 1:
                if len(items) > 1:
                    check(sum(flags[0]) == 0, "unreported orientation")
                    data["multiple_unproductive"] += 1
                continue
            a, b = flags
            winners = sum(a)
            check(winners == sum(b) and winners in (1 << (h-2), 1 << (h-1)),
                  "cardinality", h, row, tag)
            check(not any(u and v for u, v in zip(a, b, strict=True)), "intersection")
            data["two_patterns"] += 1
            ma, mb = margins(a, faces), margins(b, faces)
            changed = [i for i in range(h) if ma[i] != mb[i]]
            if winners == 1 << (h-2):
                check(len(changed) in (1, 2), "directions", changed)
                for i in changed:
                    check(all(abs(x-y) == 1 for x, y in zip(ma[i], mb[i], strict=True)),
                          "unequal change")
            else:
                check(len(changed) <= 1 and all(n == 2 for i in changed for n in here[i]),
                      "spurious gap", h, row, changed)
            data[f"winner_{winners}_directions_{len(changed)}"] += 1
            big = any(any(n >= 4 for n in here[i]) for i in changed)
            if big:
                check(winners == 1 << (h-2), "large cell")
                data["changed_in_large_cell"] += 1
    return dict(sorted(data.items()))


def synthetic(h):
    """Construct every possible character support and sign for this width."""
    def build(first, second, a, b):
        row = []
        for x in range(1 << h):
            def sign(i):
                return -1 if i >= 0 and (x >> i) & 1 else 1
            g = (a * sign(first) + b * sign(second)) // 2
            # Alternative table increases every even cell by one.
            row.append(4 if not g else int(g > 0) + x.bit_count() % 2)
        return tuple(row)
    for i in range(-1, h):
        for j in range(-1, i+1):
            for a, b in product((1, -1), repeat=2):
                if i != j or a == b:
                    yield build(i, j, a, b)


def execute():
    data = {"3": inspect(3, product(range(5), repeat=8))}
    for h in range(4, 9):
        data[str(h)] = inspect(h, synthetic(h))
    return data


if __name__ == "__main__":
    receipt = Path(__file__).with_name("exhaust.json")
    text = json.dumps(execute(), indent=2, sort_keys=True) + "\n"
    if receipt.exists():
        check(receipt.read_text(encoding="utf8") == text, "receipt mismatch")
    else:
        with receipt.open("x", encoding="utf8") as f:
            f.write(text)
    print(text, end="")
