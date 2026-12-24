"""Decode the original masks and form each residual menu directly."""

from collections import Counter
from dataclasses import dataclass
from math import comb

from . import ARMS, BOUNDARIES, PREFIX, WIDTH, require

# paper/first-horizon.tex. The first five masks are common, the last two give e.
MASKS = (638186392, 946740766, 1066377184, 1072700416, 1073733632, 357390677, 725796557)

# The independent binomial reduction in tools/mixture/crosscheck.md.
LOCAL = {
    "distance": (
        (48, 48, 48),
        (74, 50, 50),
        (150, 40, 40),
        (222, 25, 25),
        (242, 20, 18),
        (240, 16, 8),
    ),
    "union": (
        (48, 48, 48),
        (64, 50, 50),
        (120, 45, 44),
        (192, 29, 25),
        (232, 18, 11),
        (240, 16, 8),
    ),
}
GLOBAL = {
    "distance": (85724536788, 17664611434, 16544781356),
    "union": (79713732888, 18226912444, 16379968991),
}


@dataclass(frozen=True)
class Menu:
    boundary: str
    threshold: int
    arm: str
    multiplicity: int
    words: tuple[int, ...]

    @property
    def key(self):
        t = "minus" if self.threshold < 0 else str(self.threshold)
        return f"{self.boundary}-{t}-{self.arm}"

    @property
    def columns(self):
        return tuple(
            sum(1 << i for i, w in enumerate(self.words) if w & (1 << j)) for j in range(WIDTH)
        )

    @property
    def n(self):
        return len(self.words)

    @property
    def optimum(self):
        return LOCAL[self.boundary][1 + self.threshold][1 + ARMS.index(self.arm)]


def _slices(boundary):
    # Name order within the large seed is the bit order of the original masks.
    large = []
    for i in range(30):
        bits = [(mask >> i) & 1 for mask in MASKS]
        site = sum(x << j for j, x in enumerate(bits[:5]))
        large.append((site, bits[5], bits[6]))
    sizes = Counter(w for w, _, _ in large)
    common = sorted(row for row in large if sizes[row[0]] == 1 and row[1] != row[2])
    fixed = {w for w, a, b in large if sizes[w] == 1 and a == b}
    small = common + [(0, 1, 0), (0, 0, 1)]
    if boundary == "union":
        changed = {0} | {w for w, a, b in large if sizes[w] == 2 and a != b}
        changed -= fixed
    else:
        changed = {w for w in range(32) if min((w ^ v).bit_count() for v, _, _ in common) == 1}
    require(len(common) == 4 and not (changed & fixed), "invalid guarded seed")
    middle = common + [(w, 1 - i, i) for w in sorted(changed) for i in range(2)]
    middle.extend((w, i, i) for w in sorted(fixed) for i in range(2))
    return large, middle, small


def menus():
    weights = Counter()
    for q in range(PREFIX + 1):
        weights[max(-1, min(4, 16 - q))] += comb(PREFIX, q)
    require(sum(weights.values()) == (1 << PREFIX), "incomplete prefix decomposition")
    for boundary in BOUNDARIES:
        large, middle, small = _slices(boundary)
        mass = sum(
            comb(32, q) * len(large if q < 16 else middle if q == 16 else small) for q in range(33)
        )
        require(mass == GLOBAL[boundary][0], "unrestricted population")
        for t in range(-1, 5):
            names = []
            for suffix in range(8):
                ones = suffix.bit_count()
                block = large if ones < t else middle if ones == t else small
                for w, a, b in block:
                    # The known prefix parity has already been removed from e.
                    x = w | (suffix << 5) | ((ones & 1) << 8)
                    names.append((x ^ (a << 8), x ^ (b << 8)))
            require(len(names) == LOCAL[boundary][1 + t][0], "residual population")
            for i, arm in enumerate(ARMS):
                words = tuple(row[i] for row in names)
                require(len(set(words)) == len(words), "duplicate complete responses")
                yield Menu(boundary, t, arm, weights[t], words)
