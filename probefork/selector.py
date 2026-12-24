"""Run the first trained numerical policy on a new table, with only the standard library.

The study itself uses float32 batched kernels. This inference implementation
uses Python floats, so ties near machine precision may resolve differently.
"""

from __future__ import annotations

from functools import cache, lru_cache
from importlib.resources import files
import json
import math

from .core import Observation, Table, prove

try:
    from math import sumprod
except ImportError:  # Python 3.11

    def sumprod(x, y):
        return math.fsum(a * b for a, b in zip(x, y, strict=True))


@cache
def _parameters():
    source = files("probefork").joinpath("data", "selector.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    if data["format"] != "probefork-scalar-v1":
        raise ValueError("unexpected policy format")
    return data


class Selector:
    """Frozen seed 101, trained on 16-row circuits. No shared episode state.

    The portable implementation uses unbounded integer row masks. More
    candidates increase pairwise feature cost quadratically. Counts above
    24 are outside the original native implementation's evaluation range.
    """

    def __init__(self, table: Table):
        if table.m > 25:
            raise ValueError("the trained feature encoder supports up to 25 tests")
        self.table = table
        self.reps = [(s & -s, s.bit_count()) for s in table.blocks]
        self.words = {
            i: sum((1 << j) for j, c in enumerate(table.columns) if i & c) for i, _ in self.reps
        }
        self._branch = lru_cache(maxsize=8192)(self._describe)
        self._scores = lru_cache(maxsize=4096)(self._predict)

    def _describe(self, s, h):
        """One side of a prospective split, derived from public responses only."""
        if not s:
            return (0.0,) * 16
        t = self.table
        w = s.bit_count()
        reps = [(i, r) for i, r in self.reps if i & s]
        k = len(reps)
        mask = sum(i for i, _ in reps)
        cuts = [min(s & c, s & ~c) for c in t.columns if 0 < (s & c) < s]
        counts = [min(c.bit_count(), w - c.bit_count()) for c in cuts]
        sizes = [min((c & mask).bit_count(), k - (c & mask).bit_count()) for c in cuts]
        unique = set(cuts)
        m = max(t.m, 1)
        out = (
            w / t.n,
            k / t.n,
            k / (k + (1 << (h - 1))),
            sum(r * r for _, r in reps) / (w * w),
            sum(r == 1 for _, r in reps) / k,
            2 * max(counts, default=0) / w,
            2 * max(sizes, default=0) / k,
            2 * sum(counts) / (m * w),
            2 * sum(sizes) / (m * k),
            len(cuts) / m,
            len(unique) / m,
        )
        if k == 1:
            return out + (0.0,) * 5
        one = two = nearest = isolated = hard = 0
        for i, r in reps:
            dist = [(self.words[i] ^ self.words[j]).bit_count() for j, _ in reps if j != i]
            one += dist.count(1)
            two += dist.count(2)
            nearest += r * min(dist)
            smallest = min(((c if c & i else s ^ c) & mask).bit_count() for c in unique)
            isolated += r * (smallest == 1)
            hard = max(hard, smallest)
        return out + (
            one / (k * (k - 1)),
            two / (k * (k - 1)),
            nearest / (w * m),
            isolated / w,
            hard / k,
        )

    def features(self, live: int, remaining: int, j: int) -> tuple[float, ...]:
        if not 1 <= remaining <= 8:
            raise ValueError("expected 1–8 remaining tests")
        col = self.table.columns[j]
        a = self._branch(live & col, remaining)
        b = self._branch(live & ~col, remaining)
        u, v = sorted([a, b])
        return tuple(z for xy in zip(u, v, strict=True) for z in xy) + (
            remaining / 8,
            self.table.m / 25,
        )

    @staticmethod
    def _predict(features):
        p = _parameters()
        grid = p["grid"]
        x = []
        for val in features:
            pos = 16 * val
            lo = min(int(pos), 15)
            x.extend(a + (b - a) * (pos - lo) for a, b in zip(grid[lo], grid[lo + 1], strict=True))
        hidden = []
        for weights, bias in zip(p["weight"], p["bias"], strict=True):
            z = sumprod(x, weights) + bias
            hidden.append(z / (1 + math.exp(-z)))
        return sumprod(hidden, p["output"]) + p["offset"]

    def logits(self, live: int, remaining: int) -> dict[int, float]:
        return {
            j: self._scores(self.features(live, remaining, j)) for j in self.table.splitters(live)
        }

    def choose(self, live: int, remaining: int) -> int | None:
        if remaining <= 0:
            return None
        scores = self.logits(live, remaining)
        return max(scores, key=scores.get, default=None)

    def __call__(self, obs: Observation):
        if obs.table != self.table:
            raise ValueError("policy bound to another menu")
        j = self.choose(obs.live, obs.remaining)
        return prove(self.table, obs.history) if j is None else j
