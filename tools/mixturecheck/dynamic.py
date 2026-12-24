"""Independent bottom-up calculation, including the cost of all terminal outcomes."""

from __future__ import annotations

from functools import cache

from . import check, slices, total, zone


@cache
def subcubes(width):
    """All observations of the permanent bits, including the masked bit if present."""
    index = {}
    layers = []
    for d in range(width + 1):
        layer = []
        for free in range(1 << width):
            if free.bit_count() != d:
                continue
            for fixed in range(1 << width):
                if fixed & free:
                    continue
                allowed = sum(1 << w for w in range(1 << width) if w & ~free == fixed)
                children = []
                for j in range(width):
                    bit = 1 << j
                    if bit & free:
                        children.append(
                            (j, index[free ^ bit, fixed], index[free ^ bit, fixed | bit])
                        )
                i = index[free, fixed] = len(index)
                layer.append((i, allowed, children))
        layers.append(layer)
    check(index[(1 << width) - 1, 0] == 3**width - 1, "root position")
    return layers


def outcomes(t, b, rule, base):
    result = []
    for w in range(t + 1):
        rows = slices(rule)[zone(w, b)]
        if base:
            sites = [site for site, _, _ in rows]
            left = set(sites)
            right = {s for s in sites if sites.count(s) == 2}
        else:
            left = {s | ((a ^ (w & 1)) << 5) for s, a, c in rows}
            right = {s | ((c ^ (w & 1)) << 5) for s, a, c in rows}
            check(len(left) == len(right) == len(rows), "signature collisions")
        result.append((sum(1 << x for x in left), sum(1 << x for x in right)))
    return result


def full(t, b, rule, *, base=False):
    """Search all query orders, allowing stops for free. No forced tag prefix."""
    width = 5 if base else 6
    budget = t + 3
    remain = t + width - budget
    n = total(t, b, rule)
    # Maximize this scalar to maximize successes, then minimize tests across all rows.
    unit = 2 * n * budget + 1
    support = outcomes(t, b, rule, base)
    layers = subcubes(width)
    columns = 3**width

    def decode(score):
        hits = (score + unit - 1) // unit
        return [hits, hits * unit - score]

    def leaf(allow, groups):
        a = sum((allow & x).bit_count() for x, y in groups)
        c = sum((allow & y).bit_count() for x, y in groups)
        if base:
            # Here a counts occupied ordinary words and c counts doubled words.
            size = a + c
            v = size * unit if a == 1 else 0
            return size, size, a, v, v, 2 * v, 2 * v
        v, w = int(a == 1) * unit, int(c == 1) * unit
        return a, c, a, v, w, v + w, v + w

    previous = []
    forced = {}
    states = 0
    for s in range(t + 1):  # how many tags have not been read
        current = []
        for q in range(t - s + 1):  # ones among the purchased tags
            layer = [None] * columns
            if s:
                old0 = previous[q]
                old1 = previous[q + 1]
            for d in range(max(0, remain - s), width + 1):
                h = s + d - remain
                states += len(layers[d])
                if h == 0:
                    groups = [support[q + z.bit_count()] for z in range(1 << s)]
                    for i, allow, _ in layers[d]:
                        layer[i] = leaf(allow, groups)
                    continue
                for i, _, edges in layers[d]:
                    options = [(j, layer[u], layer[v]) for j, u, v in edges]
                    if s:
                        options.append((-1, old0[i], old1[i]))
                    _, first, second = options[0]
                    size = first[0] + second[0]
                    classes = first[2] + second[2]
                    a = c = size * unit if classes == 1 else 0
                    raw = counts = 2 * a
                    for j, low, high in options:
                        check(
                            low[0] + high[0] == low[1] + high[1] == size, "unequal pre-final counts"
                        )
                        if h > 1:
                            check(low[0] == low[1], "unequal pre-final forecast")
                        check(low[2] + high[2] == classes, "inconsistent class total")
                        v = low[3] + high[3] - size
                        w = low[4] + high[4] - size
                        a = max(a, v)
                        c = max(c, w)
                        raw = max(raw, low[5] + high[5] - 2 * size)
                        counts = max(counts, low[6] + high[6] - 2 * size)
                        if s == t and d == width:
                            name = "tag" if j < 0 else ("e" if j == 5 else str(j))
                            check(v >= -size and w >= -size, "root charge")
                            forced[name] = [decode(v), decode(w)]
                    if h == 1:
                        counts = a + c
                    check(raw <= counts <= a + c, "information order")
                    layer[i] = (size, size, classes, a, c, raw, counts)
            current.append(layer)
        previous = current
    x, y, _, a, c, raw, counts = previous[0][-1]
    check(x == y == n, "population")
    if base:
        return {
            "rows": n,
            "states": states,
            "base": decode(a),
            "forced": {j: v[0] for j, v in forced.items()},
        }
    return {
        "rows": n,
        "states": states,
        "left": decode(a),
        "right": decode(c),
        "raw": decode(raw),
        "counts": decode(counts),
        "known": decode(a + c),
        "forced": forced,
    }
