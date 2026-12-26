"""Replay compact menus and check the asymptotic resource bounds with integer counts."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

from tools.resetlp.replay import circuit_check
from tools.retestbound.limit import price, recovery

from .blocks import Menu, subset_family
from .linear import require
from .resources import estimates


def traverse(menu, address):
    """Run the actual decision rule on a target, all one-bit rivals and all depths."""
    word = menu.target(address)
    d = len(address)
    require(len(set(word.path)) == d, "repeated purchase")
    require(tuple(word.bits >> i & 1 for i in word.path) == address, "wrong readings")
    for depth in range(menu.depth-menu.spare, menu.depth+1):
        path, last = menu.walk(depth, word.bits)
        require(last == int(depth == d), "wrong tree")
        if depth == d:
            require(path == word.path, "address path")
        for i in word.path:
            _, value = menu.walk(depth, word.bits ^ (1 << i))
            require(not value, "one flip rejoined", d, i)
    return word


def population(menu):
    """Expand every address, pairing targets on the two versions of a single sensor."""
    rows, paths = [], {}
    for j in range(menu.spare+1):
        d = menu.depth-j
        copies = int(menu.depth // recovery(j))
        for stem in product((0, 1), repeat=d-1):
            address = (*stem, 1)
            word = traverse(menu, address)
            paths[address] = frozenset(word.path)
            for tag in range(4):
                base = (word.bits << 3) | tag
                rows.extend((base, x, x, 1-x) for _ in range(copies) for x in (0, 1))
                parity = tag.bit_count() % 2
                rows.extend((base ^ (8 << i), parity, 1-parity, 1-parity) for i in word.path)
    rows.extend((4 | tag, x, x, x) for tag in range(4) for x in (0, 1))
    require(Counter((w, y) for w, _, y, _ in rows) == Counter((w, z) for w, _, _, z in rows),
            "frozen law mismatch")
    require(set().union(*paths.values()) == set(range(menu.width)), "unused ordinary test")
    return rows, paths


def mixed_optima(rows, width, D):
    """Optimize on mixed atoms alone. This receives no addresses or path labels."""
    weights = Counter(w for w, x, y, z in rows if x == y and x != z)
    blocked = {w for w, x, y, z in rows if x != y}
    require(all(x == y or y == z for _, x, y, z in rows), "wrong blocker law")
    require(blocked.isdisjoint(weights), "uncertifiable target")
    words = [*weights, *sorted(blocked)]
    cols = [sum((w >> j & 1) << i for i, w in enumerate(words)) for j in range(width)]
    start = (1 << len(words))-1
    good = (1 << len(weights))-1

    @cache
    def count(s):
        return sum(n for i, n in enumerate(weights.values()) if s >> i & 1)

    @cache
    def tree(s, t):
        if not s & good:
            return 0
        if not s & ~good:
            return count(s)
        if t == 0:
            return 0
        return max((tree(s & x, t-1)+tree(s & ~x, t-1) for x in cols if 0 < s & x < s),
                   default=0)

    def fixed(selected):
        mask = sum(1 << i for i in selected)
        rivals = {w & mask for w in blocked}
        return sum(n for w, n in weights.items() if w & mask not in rivals)

    adaptive = [tree(start, depth) for depth in range(D+1)]
    batch = [max(map(fixed, combinations(range(width), depth))) for depth in range(D+1)]
    tree.cache_clear()
    denominator = 2*len(rows)
    a = sum(F(value, denominator << (D+1-i)) for i, value in enumerate(adaptive))
    f = max(F(value, denominator)*(1-F(1, 1 << (D+1-i))) for i, value in enumerate(batch))
    return dict(adaptive=adaptive, batch=batch, a=str(a), f=str(f), ratio=str(a/f))


def small(*, devices=False):
    """All 824 names and all ordinary lists up to cost four."""
    menu = Menu(4, 1, 1, {(0,): (0,), (1,): (1,)})
    rows, paths = population(menu)
    width = menu.width+3
    if devices:
        circuit_check(rows, width)
    exact = mixed_optima(rows, width, menu.depth)
    require(exact["a"] == "18/103" and exact["f"] == "2/103", "optimum")
    return dict(names=len(rows), ordinary=width, addresses=len(paths), **exact)


def pairs():
    """All affordable pairs in a two-block, two-depth example."""
    menu = Menu(9, 1, 2, subset_family(2, 4))
    rows, paths = population(menu)
    affordable = 0
    for a, b in combinations(paths, 2):
        if len(paths[a] | paths[b]) <= menu.depth:
            affordable += 1
            require(len(a) == len(b) == 8 and a[:-2] == b[:-2], "extra path")
    require(affordable == 64, "missing affordable pairs")
    return dict(names=len(rows), ordinary=menu.width+3, addresses=len(paths),
                pairs=len(paths)*(len(paths)-1)//2, affordable=affordable)


def suffixes():
    """Enumerate unions in the final subtrees, beyond the two-depth example."""
    result = []
    for j in range(5):
        paths = []
        for key in product(range(2), repeat=j):
            paths.append({key[:i] for i in range(j+1)})
        costs = [min(len(set.union(*part)) for part in combinations(paths, r))
                 for r in range(1, len(paths)+1)]
        require(costs == [j+1+price(r) for r in range(1, len(paths)+1)], "suffix cost", j)
        result.append(costs)
    return result


def stress():
    """Realize selected paths implicitly. The exponential population is not expanded."""
    rng = Random(261429)
    result = []
    for depth, spare, k, alphabet in ((13, 1, 3, 3), (26, 1, 5, 7), (57, 2, 7, 13)):
        menu = Menu(depth, spare, k, subset_family(k, alphabet))
        flips = cases = 0
        for j in range(spare+1):
            d = depth-j
            for offset in range(32):
                bits = (offset,)*(d-1) if offset < 2 else tuple(rng.randrange(2) for _ in range(d-1))
                traverse(menu, (*bits, 1))
                cases += 1
                flips += d
        require(menu.separation < k, "no overlapping subsets exercised")
        result.append(dict(depth=depth, k=k, blocks=menu.prefix//k, addresses=cases,
                           separation=menu.separation, flips=flips, trees=spare+1))
    return result


def check(*, devices=False):
    return dict(small=small(devices=devices), paired=pairs(), final_subtrees=suffixes(), overlap=stress(),
                resources=estimates())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="print recomputed record")
    parser.add_argument("--devices", action="store_true",
                        help="also compile and simulate the full 824-name circuit")
    args = parser.parse_args()
    evidence = check(devices=args.devices)
    if args.print:
        print(json.dumps(evidence, sort_keys=True, indent=2))
    else:
        saved = json.loads(Path(__file__).with_name("receipt.json").read_bytes())
        require(evidence == saved, "resource record mismatch")
        print("Verified all compact-menu checks, including", evidence["small"]["names"],
              "names and", evidence["paired"]["pairs"], "path pairs.")
