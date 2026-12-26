"""Count discrete resamples, preserving ties and interpolating exact ranks."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import NamedTuple


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Summary(NamedTuple):
    lower: Fraction
    upper: Fraction
    nonpositive: int


@dataclass(frozen=True)
class Law:
    # Each integer is one seed's change in certification times scale.
    scores: tuple[int, ...]
    scale: int
    edge: int  # Tail probability 1/edge.

    def __post_init__(self):
        require(2 <= len(self.scores) <= 24, "unsupported number of seeds")
        require(self.scale > 0 and self.edge > 2, "invalid units or tail probability")
        require(all(type(v) is int for v in self.scores), "expected integer scores")

    @property
    def n(self):
        return len(self.scores)

    @property
    def total(self):
        return self.n**self.n

    def ranks(self):
        """Two neighboring zero-based indices for each Type 7 quantile."""
        last = self.total - 1
        i, remainder = divmod(last, self.edge)
        j = i + int(remainder > 0)
        return i, j, last - j, last - i

    def summarize(self, count, a, b, c, d):
        require(0 <= count <= self.total and a <= b <= c <= d, "invalid order statistics")
        for rank, score in zip(self.ranks(), (a, b, c, d), strict=True):
            require((rank < count) == (score <= 0), "inconsistent nonpositive count")
        weight = Fraction((self.total - 1) % self.edge, self.edge)
        lower = (a + weight * (b - a)) / (self.n * self.scale)
        upper = (d + weight * (c - d)) / (self.n * self.scale)
        return Summary(lower, upper, count)

    def packed(self):
        """Convolve small integer scores by packing coefficients as base-B digits."""
        width = (self.total.bit_length() + 7) // 8
        minimum, maximum = min(self.scores), max(self.scores)
        length = (maximum - minimum) * self.n + 1
        require(width * length <= 2**20, "use the sparse solver for wide supports")
        shifts = [8 * width * (x - minimum) for x in self.scores]

        # The coefficient of degree t counts ordered resamples with sum
        # t + n * minimum. Every coefficient is strictly less than B.
        poly = 1
        for _ in range(self.n):
            poly = sum(poly << shift for shift in shifts)
        digits = poly.to_bytes(length * width, "little")
        ranks = self.ranks()
        values = []
        cdf = nonpositive = 0
        for i in range(length):
            cdf += int.from_bytes(digits[i * width : (i + 1) * width], "little")
            score = i + self.n * minimum
            if score <= 0:
                nonpositive = cdf
            while len(values) < len(ranks) and cdf > ranks[len(values)]:
                values.append(score)
        require(cdf == self.total and len(values) == 4, "incomplete bootstrap law")
        return self.summarize(nonpositive, *values)

    def literal(self):
        """Enumerate all ordered resamples for small controls only."""
        require(self.total <= 100_000, "literal control too large")
        values = sorted(map(sum, product(self.scores, repeat=self.n)))
        return self.summarize(sum(v <= 0 for v in values), *(values[i] for i in self.ranks()))


def build(scratch):
    """Build the meet-in-the-middle solver in project scratch space."""
    source = Path(__file__).with_name("sums.cpp")
    scratch.mkdir(parents=True, exist_ok=True)
    exe = scratch / ("seedlaw-" + sha256(source.read_bytes()).hexdigest()[:12])
    temp = exe.with_suffix(f".{os.getpid()}.bin")
    cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror"]
    subprocess.run([*cmd, str(source), "-o", str(temp)], check=True)
    temp.replace(exe)
    return exe.resolve()


def sparse(laws, exe):
    """Ask for ranks and nonpositive mass using integer-weighted half sums."""
    lines = []
    for law in laws:
        require(law.n <= 16, "the sparse solver handles at most 16 seeds")
        lines.append(" ".join(map(str, (law.n, *law.scores, *law.ranks()))))
    raw = subprocess.check_output([exe], input="\n".join(lines) + "\n", text=True)
    return [
        law.summarize(*map(int, line.split()))
        for law, line in zip(laws, raw.splitlines(), strict=True)
    ]


def controls(exe=None):
    """Ties, interpolation, zeros, exact unit changes and a 64-bit boundary."""
    tiny = [
        Law((-2, 4), 4, 160),
        Law((-1, 0, 1), 10, 3),
        Law((-3, -1, 0, 1, 4), 5, 240),
        Law((1, 1, 2, 2, 3, 3), 5, 160),
        Law((0, 0, 0), 25, 240),
        Law((-5, -2, -1, -1), 5, 160),
    ]
    reference = [example.literal() for example in tiny]
    require(reference[0].lower == Fraction(-311, 640), "linear interpolation")
    require(reference[0].upper == Fraction(631, 640), "upper interpolation")
    boundary = Law((-1,) * 16, 1, 160)
    cases = [*tiny, boundary]
    reference.append(Summary(Fraction(-1), Fraction(-1), 2**64))
    require([law.packed() for law in cases] == reference, "packed convolution")
    if exe:
        require(sparse(cases, exe) == reference, "weighted half sums")
    return len(cases)
