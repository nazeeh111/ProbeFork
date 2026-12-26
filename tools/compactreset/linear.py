"""Check a proof advantage of 2**(d-1) with just 2*d installed tests."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json

from probefork import Family, Panel, Table
from probefork.generate import stratified
from probefork.realize import circuit, grating
from tools.resetcheck.solver import adaptive, batches


def require(ok, *detail):
    if not ok:
        raise ValueError(detail)


def rows(d):
    """Yield the 2*d-1 ordinary answers, then the control and versions X, Y, Z."""
    require(type(d) is int and d >= 4, "at least three address bits required")
    for address in product((0, 1), repeat=d-1):
        parity = sum(address) % 2
        x = (*address, 1)
        word = [x[0]]
        path = [0]
        for previous, answer in zip(x[:-1], x[1:], strict=True):
            path.append(len(word)+previous)
            word.extend(answer ^ previous ^ t for t in (0, 1))
        # The same d blockers serve all d copies of the target pair.
        for test in path:
            for i in (0, 1):
                yield (*word, parity, i, i, 1-i)
            other = word.copy()
            other[test] ^= 1
            yield (*other, parity, parity, 1-parity, 1-parity)
    # These two neutral pairs prevent complementary installed versions.
    for bit, i in product((0, 1), repeat=2):
        yield (*((bit,)*(2*d-1)), bit, i, i, i)


def walk(word):
    """Return the ordinary path chosen by the actual answers, including after a flip."""
    path = [0]
    for start in range(1, len(word), 2):
        path.append(start+word[path[-1]])
    return tuple(path)


def columns(data):
    return tuple(sum(bit << i for i, bit in enumerate(col)) for col in zip(*data, strict=True))


def verify(d, data):
    """Check all path requirements, all blockers and the instrument matching conditions."""
    count = 1 << (d-1)
    n = len(data)
    require(n == 3*d*count+4 and all(len(row) == 2*d+3 for row in data), "library size")
    grouped = Counter(data)
    targets = {row[:-4] for row in data if row[-3] == row[-2] != row[-1]}
    paths, blockers = set(), set()
    for word in targets:
        path = walk(word)
        paths.add(frozenset(path))
        require(word[path[-1]] == 1, "lost target")
        parity = sum(word[j] for j in path[:-1]) % 2
        for i in (0, 1):
            require(grouped[*word, parity, i, i, 1-i] == d, "target pair")
        for j in path:
            other = (*word[:j], 1-word[j], *word[j+1:])
            require(grouped[*other, parity, parity, 1-parity, 1-parity] == 1, "missing blocker")
            require(other[walk(other)[-1]] == 0, "blocker follows an accepting path")
            blockers.add(other)
    require(len(targets) == len(paths) == count and len(blockers) == d*count, "merged paths")
    for bit, i in product((0, 1), repeat=2):
        require(grouped[*((bit,)*(2*d-1)), bit, i, i, i] == 1, "neutral pair")

    *base, control, x, y, z = columns(data)
    old = Table(n, base)
    refined = Table(n, (*base, x)).blocks
    require(old.blocks != refined, "sensor does not refine")
    for version in (control, x, y, z):
        menu = Table(n, (*base, version))
        keys = {min(col, col ^ old.full) for col in menu.columns}
        require(0 not in keys and len(keys) == 2*d, "redundant query")
        require(version.bit_count() == x.bit_count(), "unbalanced control")
        require(menu.blocks == (old.blocks if version == control else refined), "partition")
    for variant in (y, z):
        require(variant not in (x, x ^ old.full), "redundant sensor version")
        require(stratified(base, refined, x, variant), "stratified outcome counts")
    require(Counter((r[:-4], r[-2]) for r in data) == Counter((r[:-4], r[-1]) for r in data),
            "different frozen laws")


def devices(data, external=False):
    """Compile d=4. Two unoffered tag bits give the four copies distinct masks."""
    seen = Counter()
    tagged = []
    for row in data:
        index = seen[row]
        require(index < 4, "too many copies")
        tagged.append((index & 1, index >> 1, *row))
        seen[row] += 1
    table = Table(len(data), columns(tagged))
    for compiler in (circuit, grating):
        setup, probes = compiler(table)
        require(len({json.dumps(h, sort_keys=True) for h in setup["hypotheses"]}) == len(data),
                "indistinct physical specimens")
        ordinary = probes[2:-4]

        def panel(extra):
            tests = ordinary+extra
            return Panel.from_dict(dict(**setup, probes=tests, invert=[0]*len(tests)))

        base = panel([])
        control, x, y, z = (panel([p]) for p in probes[-4:])
        for other in (y, z):
            pair = Family(base, x, other, control, len(ordinary))
            Family.from_dict(json.loads(json.dumps(pair.as_dict()))).check()
        all_tests = panel(probes[-4:])
        require(all_tests.compile().rows() == data, "wrong simulated response", compiler.__name__)
        if external:
            from tools import optical_replay, verilog_replay
            engine = verilog_replay if compiler is circuit else optical_replay
            require(engine.replay(all_tests.as_dict()) == list(map(list, data)),
                    "independent replay", compiler.__name__)


def optimize(d, data):
    """Price every tree and fixed list through budget d+2 by integer likelihoods."""
    width, budget = 2*d-1, d+2
    packed = [(sum(bit << i for i, bit in enumerate(r[:-4])), *r[-3:]) for r in data]
    trees = adaptive(packed, width, budget)
    lists = batches(packed, width, budget)
    half = Fraction(1, 2)
    addresses = 1 << (d-1)
    share = Fraction(2*d*addresses, len(data))
    for b in range(budget+1):
        proof = share/4 if b == budget else 0
        guess = half + share/2*(1-half**max(0, b-1))
        expected = [(0, guess)]
        if proof:
            expected.insert(0, (proof/addresses, half+share/4))
        require(trees[b] == (proof, guess, guess), "adaptive optimum", d, b)
        require(lists[b] == expected, "fixed frontier", d, b)
    return trees[-1][0], lists[-1][0][0], trees[-1][2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", action="store_true",
                        help="also use Icarus and independent field summation at d=4")
    args = parser.parse_args()
    for d in range(4, 11):
        data = tuple(rows(d))
        verify(d, data)
        if d == 4:
            devices(data, args.devices)
            print("Serialized circuits and gratings verified." if not args.devices else
                  "Serialized devices, Icarus and independent diffraction verified.", flush=True)
        if d <= 5:
            a, f, g = optimize(d, data)
            print(f"d={d}  names={len(data)}  budget={d+2}  adaptive={a}  fixed={f}  "
                  f"ratio={a/f}  best guess for either={g}", flush=True)
    print("Checked every path, blocker and matched menu for d=4 through 10.")


if __name__ == "__main__":
    main()
