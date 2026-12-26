"""Count extra purchases by first decisive history, without consulting future outcomes."""

from collections import Counter, defaultdict
from functools import cache

from .measurements import check

MASKS = {h: tuple(mask for mask in range(128) if mask.bit_count() == h) for h in range(1, 5)}


def reasons(words, row):
    by_test = [sum((1 << i) for i, x in enumerate(words) if (x >> j) & 1) for j in range(7)]
    possible = sum(1 << w for w, s in enumerate(row["minimum"]) if s < 8)

    @cache
    def reason(live, depth):
        ids = [i for i in range(32) if (live >> i) & 1]
        if len({i % 16 for i in ids}) == 1:
            return "proved"
        if not (live & possible):
            return "impossible"
        # For at least one live name, can the remaining purchases hit all
        # differences from every other name? A prefix of a successful path
        # is itself a fixed witness. Extra tests may pad a shorter witness.
        for w in ids:
            if possible & (1 << w):
                differences = {words[w] ^ words[z] for z in ids if z % 16 != w % 16}
                if any(all(diff & bits for diff in differences) for bits in MASKS[depth]):
                    return "remaining"
        return "deadline"

    @cache
    def assess(tree, budget):
        charges = Counter()

        def visit(live, node, left, first):
            if left == 0:
                return
            j = tree[node]
            if j < 0:
                return
            decisive = reason(live, left) if first == "remaining" else first
            charges[decisive] += live.bit_count()
            one = live & by_test[j]
            check(0 < one < live, "illegal deployment split")
            visit(live ^ one, 2 * node + 1, left - 1, decisive)
            visit(one, 2 * node + 2, left - 1, decisive)

        visit(2**32 - 1, 0, budget, "remaining")
        return charges

    totals = defaultdict(Counter)
    for h, values in row["runs"].items():
        for label, report in values["runs"].items():
            costs = assess(tuple(report["tree"]), int(h))
            check(costs.total() == sum(report["spent"]), "wrong cost", label, row["id"])
            totals[label.split("-")[0] + h].update(costs)
    return totals


def stopping(rows, sources):
    out = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for key, totals in reasons(sources[row["id"]], row).items():
            out[row["domain"]][key].update(totals)
    return {
        src: {
            k: {x: value[x] for x in ("proved", "impossible", "deadline", "remaining")}
            for k, value in row.items()
        }
        for src, row in out.items()
    }
