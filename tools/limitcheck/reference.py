"""Count leaves by their joint survivor multiplicities without enumerating candidate names."""

from collections import Counter, defaultdict
from itertools import product
from math import comb


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def labels(s):
    """For each majority word count transitions under a flip of its selected bit."""
    n = s**3
    words = {}
    for mask in range(1 << s):
        on = [i for i in range(s) if mask & (1 << i)]
        j = 0
        for power in (4, 3, 2, 1):
            j = j * s + sum(i**power for i in on) % s
        words[mask] = (2 * (sum(i**5 for i in on) % s) < s - 1, j)
    moves = Counter()
    for other in range(n):
        for bit in (0, 1):
            before = other + bit > n // 2
            after = other + 1 - bit > n // 2
            moves[before, after] += comb(n - 1, other)
    mass = Counter()
    for mask, (flag, j) in words.items():
        block = j // n
        before = (mask >> block) & 1
        for after in (0, 1):
            partner = mask ^ ((before ^ after) << block)
            if not flag or words[mask] != words[partner]:
                mass[j] += moves[before, after] << ((s - 1) * (n - 1))

    def locate(x):
        mask = 0
        for b in reversed(range(s)):
            total = ((x >> (n * b)) & ((1 << n) - 1)).bit_count()
            mask = 2 * mask + (total > n // 2)
        enabled, j = words[mask]
        b = j // n
        new = (((x ^ (1 << j)) >> (n * b)) & ((1 << n) - 1)).bit_count() > n // 2
        partner = (mask & ~(1 << b)) | (int(new) << b)
        return enabled and words[partner] == words[mask], j

    return +mass, locate


def signals(d, q):
    """Construct all parity evaluations by successive doubling of a truth table."""
    half, length = [0], 1
    while length < d + q - 1:
        invert = (1 << length) - 1
        half = [a | ((a ^ flip) << length) for flip in (0, invert) for a in half]
        length *= 2
    bits = (1 << (d + q - 1)) - 1
    return [(a & ((1 << d) - 1), (a & bits) >> d) for value in half for a in (value, ~value)]


# Local doubleton address pairs for f = 0 and 1. Their two hidden labels
# give one row for each observed e, independently of the orientation.
PAIRS = (((0, 0), (1, 1), (0, 1), (1, 0), (0, 1)), ((1, 0),))


def edge_counts(c, i, f, closed):
    """Local P and D counts at special address bit c and measured e = i."""
    copies = 3 if closed else sum(pair[i] == c for pair in PAIRS[f])
    right = int((f ^ c) == i)
    return (copies + 1 - right, copies + right)


class Reference:
    def __init__(self, d, q, groups, locate):
        self.d, self.q, self.groups, self.locate = d, q, groups, locate
        self.high = sum(groups.values())
        self.low = (1 << d) - self.high
        self.image = signals(d, q)
        # Z_c is the set of possible addresses given prefix c. Each marker
        # position with orientation i belongs to the corresponding rectangle
        # H_j x Z_c or Z_c x H_j. Repeated orientations count only once.
        self.z = defaultdict(set)
        self.prefix = defaultdict(set)
        self.cross = defaultdict(Counter)
        for x, c in self.image:
            self.z[c].add(x)
            self.prefix[x].add(c)
            edge, j = locate(x)
            if not edge:
                self.cross[c][j] += 1
        self.tuples = 0
        for c, values in self.z.items():
            width = len(values)
            common = self.cross[c]
            # Outside the intersection both orientations are disjoint.
            self.tuples += 2 * width * (self.high - sum(common.values()))
            self.tuples += sum(t * (2 * width - t) for t in common.values())

    def marker_one(self, x, j):
        # At all-zero auxiliary outcomes the own orientation admits the entire
        # image. The opposite adds only H_j addresses outside Z_c.
        add = sum(self.groups[j] - self.cross[c][j] for c in self.prefix.get(x, ()))
        return 1 + 2 * (len(self.image) + add)

    def leaf(self, i, x, tail):
        edge, j = self.locate(x)
        if edge:
            c = (x >> j) & 1
            f = (x.bit_count() + tail.bit_count() + c) & 1
            p = tail % (1 << (self.q - 1))
            extra = 2 * self.high if x in self.z.get(p, ()) else 0
            return tuple(v + extra for v in edge_counts(c, i, f, p in self.z))
        if tail & 1:
            aux = (tail >> 1) % (1 << (self.q - 2))
            value = 1 if aux else self.marker_one(x, j)
        else:
            value = 1
            if x in self.z.get(tail // 2, ()):
                value += 4 * (self.high - self.groups[j])
        return (value, value)

    def histogram(self):
        """Counts of (left, right) sizes on each identical answer tape, including holes."""
        u = 1 << (self.q - 1)
        l, h = self.low, self.high
        out = Counter()
        # Matched edges have one endpoint of each special bit value.
        for c, i, f in product(range(2), repeat=3):
            out[edge_counts(c, i, f, False)] += (l // 2) * (u - len(self.z))
        low_hits = 0
        # Off the edges the marker separates ordinary P from R. A signal
        # address can also attract correction rows from another group.
        out[1, 1] += 2 * h * (2 * u - 2)
        background = 1 + 2 * len(self.image)
        out[background, background] += 4 * h
        for x, prefixes in self.prefix.items():
            edge, j = self.locate(x)
            if edge:
                low_hits += len(prefixes)
                continue
            clean = 2 * len(prefixes)
            out[1, 1] -= clean
            occupied = 1 + 4 * (h - self.groups[j])
            out[occupied, occupied] += clean
            out[background, background] -= 4
            hit = self.marker_one(x, j)
            out[hit, hit] += 4
        # For each fixed e, closed D sites contribute three members per
        # low prefix. Across v the unique P reading swaps between the arms.
        for extra, pairs in ((0, l * len(self.z) - low_hits), (2 * h, low_hits)):
            out[3 + extra, 4 + extra] += 2 * pairs
            out[4 + extra, 3 + extra] += 2 * pairs
        check(min(out.values()) >= 0 and out.total() == 1 << (self.d + self.q + 1), "leaf coverage")
        return +out

    def verify(self, counts):
        l, h = self.low, self.high
        population = {
            "P": 1 << (self.d + self.q),
            "D": 3 * l * (1 << self.q),
            "R": h << self.q,
            "V": 6 * l * len(self.z),
            "M": 8 * self.tuples,
        }
        check(counts["rows_by_kind"] == population, "population by family")
        check(
            (counts["label_keys"], counts["special_addresses"], counts["prefixes"])
            == (len(self.groups), l, len(self.z)),
            "address and prefix totals",
        )
        check(
            counts["common_pairs"] == 2 * h * len(self.image) - self.tuples, "orientation overlap"
        )
        hist = self.histogram()
        for i, arm in enumerate(("left", "right")):
            check(
                sum(pair[i] * n for pair, n in hist.items())
                == counts["rows"]
                == sum(population.values()),
                f"mass on {arm}",
            )
            check(
                sum(n for pair, n in hist.items() if pair[i] == 1) == counts[arm + "_policy"],
                f"prescribed count on {arm}",
            )
        return hist
