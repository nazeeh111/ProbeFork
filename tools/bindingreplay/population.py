"""Reconstruct named words and measure signed orbits without the study loader."""

from collections import Counter
import csv
from dataclasses import dataclass
from gzip import decompress
from itertools import permutations
from math import factorial

from . import ROOT, digest, require

SOURCES = {
    5: ("strict", "76b14e6db48a46d8bae35d440911b4d84ed8ac09c4a5f7beaa2300e614306af7"),
    6: ("named", "c20a55f774e07d839d2964c8cf57c880862bfcd6c0592b16990eeaeb716487ed"),
}
SIZES = {5: (12, 14, 16, 18, 20), 6: (26, 28, 30, 32, 34), 7: (38,)}
ROSTERS = {
    5: ((52, 5760), (300, 25344), (1560, 161280), (950, 105216), (476, 58752)),
    6: ((15, 168960), (59, 583680), (55, 568320), (18, 176640), (3, 23040)),
    7: ((1, 1),),
}
# Ordinary and alternative sensor masks from paper/rows-proof.tex.
EXAMPLE = (
    168435331992,
    273906925566,
    154721139936,
    274745671424,
    240520249344,
    274875809792,
    97263135316,
    178833218220,
)


@dataclass(frozen=True)
class Pair:
    width: int
    weight: int
    words: tuple[tuple[int, ...], tuple[int, ...]]

    @property
    def n(self):
        return len(self.words[0])

    @property
    def supports(self):
        return tuple(sum(1 << w for w in arm) for arm in self.words)

    def check(self):
        require(self.weight >= 1, "weight")
        for arm in self.words:
            require(len(arm) == len(set(arm)) == self.n, "nonunique responses")
            require(all(0 <= word < 1 << self.width for word in arm), "response length")
        changes = {a ^ b for a, b in zip(*self.words, strict=True)}
        require(changes == {0, 1 << (self.width - 1)}, "change must be the last reading")


def columns(n, readings):
    """Interpret bit r as named case r, with one public presentation for either arm."""
    require(all(0 <= v < (1 << n) for v in readings), "column width")
    return tuple(
        tuple(
            sum(((v >> i) & 1) << j for j, v in enumerate((*readings[:-2], last))) for i in range(n)
        )
        for last in readings[-2:]
    )


def five(a, b):
    # Sort by ordinary word, then the replaced test. Labels are immaterial
    # to the network, yet matching them matters to paired presentations.
    return tuple(
        tuple(z for p in range(16) for z in (p, p + 16) if mask >> z & 1) for mask in (a, b)
    )


def load(m):
    if m == 7:
        data = [Pair(m, 1, columns(38, EXAMPLE))]
    else:
        name, fingerprint = SOURCES[m]
        src = ROOT / f"probefork/data/{name}.tsv.gz"
        require(digest(src) == fingerprint, "changed population", name)
        data = []
        for line in decompress(src.read_bytes()).splitlines():
            n, frequency, *values = (int(x) for x in line.split())
            require(len(values) == (2 if m == 5 else 8), "invalid support record")
            words = five(*values) if m == 5 else columns(n, values[:-1])
            pair = Pair(m, frequency, words)
            require(pair.n == n, "row count")
            if m == 5:
                require(pair.supports == tuple(values), "five-test support")
            data.append(pair)
    for pair in data:
        pair.check()
    require(tuple(sorted({p.n for p in data})) == SIZES[m], "missing size")
    for n, expected in zip(SIZES[m], ROSTERS[m], strict=True):
        weights = [p.weight for p in data if p.n == n]
        require((len(weights), sum(weights)) == expected, "wrong mass", m, n)
    return data


def swap_patterns(m):
    """Small programs for each permutation of ordinary axes on a support integer."""
    for order in permutations(range(m - 1)):
        work = list(range(m - 1))
        changes = []
        for j, target in enumerate(order):
            k = work.index(target)
            if j < k:
                work[j], work[k] = work[k], work[j]
                # Coordinates j and k have weights 2^j and 2^k in each word.
                low = sum(1 << w for w in range(1 << m) if w >> j & 1 and not w >> k & 1)
                changes.append((low, (1 << k) - (1 << j)))
        yield changes


def orbit_check(pairs):
    """Compute orbit sizes by dividing group order by stabilizer size.

    Count the input weights on each orbit exactly once. In the five-test
    file more than one record can describe members of the same orbit.
    """
    m = pairs[0].width
    require(m in (5, 6), "illustration is not a census")
    pending = Counter()
    for pair in pairs:
        pending[pair.supports] += pair.weight
    reorder = list(swap_patterns(m))
    flips = []
    for i in range(1, 1 << m):
        bit = i & -i  # Consecutive Gray codes differ at this bit.
        low = sum(1 << w for w in range(1 << m) if not w & bit)
        flips.append((low, bit))
    order = factorial(m - 1) * 2 ** (m + 1)
    sizes = Counter()
    while pending:
        x, y = next(iter(pending))
        matches = mass = 0
        for moves in reorder:
            a, b = x, y
            for low, shift in moves:
                ax = (a ^ (a >> shift)) & low
                bx = (b ^ (b >> shift)) & low
                a ^= ax ^ (ax << shift)
                b ^= bx ^ (bx << shift)
            for low, shift in [(0, 0), *flips]:
                a = ((a & low) << shift) | ((a & ~low) >> shift)
                b = ((b & low) << shift) | ((b & ~low) >> shift)
                matches += int((x == a and y == b) or (x == b and y == a))
                mass += pending.pop((a, b), 0) + pending.pop((b, a), 0)
        require(matches > 0 and matches * mass == order, "invalid orbit mass", x, y, mass)
        sizes[mass] += 1
    return {str(size): count for size, count in sorted(sizes.items())}


def compare_prior(pairs, forced):
    """Only after solving, check consistency with earlier studies' forced counts."""
    m = pairs[0].width
    if m == 7:
        require(
            forced.tolist() == [[[2, 2, 2, 2, 3, 2, 2], [2, 2, 2, 2, 3, 2, 4]]],
            "seven-test reference",
        )
        return
    study = "census" if m == 5 else "namedsix"
    with (ROOT / f"results/{study}/population.tsv").open(encoding="utf8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        for pair, q, old in zip(pairs, forced, rows, strict=True):
            fields = ("support_a", "support_b") if m == 5 else ("x", "y")
            require(tuple(int(old[k]) for k in fields) == pair.supports, "prior projection")
            require(int(old["n"]) == pair.n and int(old["weight"]) == pair.weight, "prior mass")
            for side, key in enumerate(("qa", "qb")):
                require(
                    list(map(int, old[key].split(","))) == q[side].tolist(),
                    "prior forced value",
                    side,
                    key,
                )
