"""Fixed diagnoses grouped by partial readings. No package imports or fitted models."""

from dataclasses import dataclass


def require(ok, reason, *details):
    if not ok:
        raise ValueError(reason, *details)


def bits(mask):
    """Set-bit masks in order from low to high."""
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


@dataclass(frozen=True)
class Pair:
    k: int
    width: int
    left: tuple[int, ...]
    right: tuple[int, ...]

    @property
    def n(self):
        return len(self.left)

    @property
    def h(self):
        return self.k + 1

    @property
    def e(self):
        return 1 << (self.width - 1)

    def validate(self):
        require(len(self.right) == self.n > 0, "population mismatch")
        for arm in self.left, self.right:
            require(all(type(x) is int and 0 <= x < 2*self.e for x in arm), "invalid word")
            require(len(set(arm)) == self.n, "repeated word")
        require({a ^ b for a, b in zip(self.left, self.right, strict=True)} == {0, self.e},
                "expected one changed test and at least one unchanged name")


# Bits are candidate names, starting at zero. Last two masks are alternatives.
SEEDS = {
    "marginal6": (24, (10076134, 15089272, 16266112, 16768000, 16769024, 5585237, 11339445)),
    "value6": (26, (63758310, 66264696, 41685888, 58727424, 67100672, 23771477, 43427509)),
    "opening6": (26, (66876318, 38748696, 8356832, 59767808, 66060288, 23783765, 43424461)),
    "value7": (34, (13743895338, 972, 13891534896, 17116954608, 4291019760,
                     16106142768, 11453246086, 11430963529)),
    "pinned8": (34, (3485666533, 13753332522, 15372, 16156459056, 17115922416,
                      17179607088, 3288072240, 11453246134, 11453158777)),
    "opening7": (34, (3485666533, 13753332522, 15372, 16156459056, 17115922416,
                       17179607088, 11453246134, 11453158777)),
}

EXPECTED = {
    "marginal6": ((3, 3, 2, 3, 3, 3), (3, 3, 2, 3, 4, 3)),
    "value6": ((2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 3, 3)),
    "opening6": ((2, 3, 4, 3, 2, 3), (2, 3, 3, 4, 2, 3)),
    "value7": ((4, 2, 2, 2, 3, 2, 3), (3, 2, 2, 2, 3, 2, 3)),
    "pinned8": ((4, 3, 2, 3, 3, 0, 3, 3), (3, 4, 2, 3, 3, 0, 3, 3)),
    "opening7": ((4, 3, 2, 2, 3, 0, 3), (3, 4, 2, 2, 3, 0, 3)),
}


def seed(name):
    n, masks = SEEDS[name]
    m = len(masks) - 1
    require(all(0 < z < 1 << n for z in masks), "column masks outside declared population")

    def words(extra):
        return tuple(sum(((column >> i) & 1) << j
                         for j, column in enumerate((*masks[:-2], extra))) for i in range(n))

    return Pair(2, m, words(masks[-2]), words(masks[-1]))


def lift(name, d, *, codes=False):
    """Mask e with d extra shares. Optionally put d private tests before e."""
    require(type(d) is int and d >= 0, "nonnegative integer lift depth required")
    require(name in ("opening7", "pinned8") or not codes,
            "private tests require one of the seven- or eight-test opening seeds")
    core = seed(name)
    unit = core.e
    length = 1 << d
    high = unit << (2*d if codes else d)

    def rows(arm):
        for tag in range(length):
            for word in arm:
                answer = int(bool(word & unit)) ^ (tag.bit_count() % 2)
                yield (word % unit) + tag * unit + answer * high
        if codes:
            for code in range(1, length):
                for site in (57, 58):
                    marker = 64 if name == "pinned8" else 0
                    yield site + marker + code * length * unit + high

    return Pair(d + 2, high.bit_length(), tuple(rows(core.left)), tuple(rows(core.right)))
