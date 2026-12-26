"""Certify what aggregate measurements imply on small binary instruments.

An answer support is a set of distinct full binary words. Its encoding is
a nonnegative integer with one bit at each word. Row permutations have
no effect on counts or measurement policies. The reader still needs names.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import prod

from .batches import BatchDecoder, BatchMargins, _delete, _margins, _wins
from .core import Table, indices
from .implicit import _pack_columns


class EnumerationLimit(RuntimeError):
    """The search budget was exhausted. No conclusion about feasibility follows."""


@dataclass(frozen=True)
class Completions:
    """All compatible supports for a public summary, with labeled tests."""

    width: int
    supports: tuple[int, ...]
    work: int

    def tables(self) -> tuple[Table, ...]:
        """Use increasing word order as a local naming convention on each support."""
        return tuple(Table(s.bit_count(), _pack_columns(tuple(indices(s)), self.width))
                     for s in self.supports)


@lru_cache(maxsize=12)
def _order(k):
    # A rooted spanning tree of the binary cube. Edges point to a word
    # whose count has already been computed.
    items = []
    for x in range(1, 1 << k):
        low = x & -x
        i = low.bit_length()-1
        items.append((i, _delete(x, i), x ^ low, bool(x.bit_count() % 2)))
    return tuple(items)


def _join(pools, tick):
    """Match all faces using exact indices of their lower-order projections."""
    k = len(pools)
    axes = sorted(range(k), key=lambda i: len(pools[i]))
    index = []
    for depth, i in enumerate(axes):
        bucket = {}
        before = axes[:depth]
        after = axes[depth+1:]
        for z, (row, parents) in pools[i].items():
            incoming = tuple(parents[j - (i < j)] for j in before)
            outgoing = tuple(parents[j - (i < j)] for j in after)
            bucket.setdefault(incoming, []).append((z, row, outgoing))
        index.append(bucket)
    faces = [None]*k
    ids = [0]*k
    pending = []

    def search(depth):
        if depth == k:
            yield tuple(faces), tuple(ids)
            return
        need = tuple(code[depth-i-1] for i, code in enumerate(pending))
        for z, row, code in index[depth].get(need, ()):
            tick()
            faces[axes[depth]] = row
            ids[axes[depth]] = z
            pending.append(code)
            yield from search(depth+1)
            pending.pop()

    yield from search(0)


def _prune(candidates):
    """An overlap needs an extension in every table containing it."""
    while True:
        shared = {}
        for j, pool in candidates.items():
            for i in range(len(j)):
                edge = j[:i]+j[i+1:]
                options = {parents[i] for _, parents in pool}
                if edge in shared:
                    shared[edge].intersection_update(options)
                else:
                    shared[edge] = options
                if not shared[edge]:
                    return False
        changed = False
        for j, pool in candidates.items():
            choices = [shared[j[:i]+j[i+1:]] for i in range(len(j))]
            filtered = [(row, parents) for row, parents in pool
                        if all(p in choices[i] for i, p in enumerate(parents))]
            if len(filtered) < len(pool):
                candidates[j] = filtered
                changed = True
        if not changed:
            return True


def _complete(faces, cap):
    """All integer fillings of joint faces with cell counts at most cap."""
    base = [0]
    lo, hi = 0, cap
    # The join checked consistency on every square. Hence every edge
    # equation is satisfied by propagation along a single spanning tree.
    for axis, pos, prior, odd in _order(len(faces)):
        v = faces[axis][pos]-base[prior]
        if odd:
            lo, hi = max(lo, v-cap), min(hi, v)
        else:
            lo, hi = max(lo, -v), min(hi, cap-v)
        if lo > hi:
            return
        base.append(v)
    for d in range(lo, hi+1):
        yield tuple(v-d if x.bit_count() % 2 else v+d for x, v in enumerate(base))

def completions(report: BatchMargins, *, limit=250_000) -> Completions:
    """Enumerate *all* distinct supports consistent with a small public report.

    Raise ValueError for malformed or locally inconsistent reports. A locally
    valid report can still give an empty result. Charge one work unit for
    each attempted face in the join and each candidate count table. The
    search stops with EnumerationLimit instead of returning partial results.
    Memory and work can grow exponentially even for short budgets.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("provide a positive enumeration limit")
    decoder = BatchDecoder(report)
    h, m = decoder.budget, decoder.width
    axes = tuple(range(m))
    # BatchDecoder has checked every overlap of the unique initial faces.
    candidates = {j: [(f, (0,)*(h-1))]
                  for j, f in zip(combinations(axes, h-1), report.faces, strict=True)}
    hits = dict(zip(combinations(axes, h), report.hits, strict=True))
    work = 0

    def tick():
        nonlocal work
        work += 1
        if work > limit:
            raise EnumerationLimit(f"exceeded {limit} assembly steps")

    for k in range(h, m+1):
        level = {}
        # Consume tight constraints first. Keep stable parent indices even
        # when some appear in no extension to a previously built sibling.
        active = {j: dict(enumerate(pool)) for j, pool in candidates.items()}
        todo = {j: tuple(j[:i]+j[i+1:] for i in range(k))
                for j in combinations(axes, k)}
        while todo:
            j = min(todo, key=lambda j: prod(len(active[t]) for t in todo[j]))
            parents_on = todo.pop(j)
            pools = [active[t] for t in parents_on]
            cells = []
            for faces, parents in _join(pools, tick):
                for row in _complete(faces, 1 << (m-k)):
                    tick()
                    if k > h or _margins(_wins(row), h, decoder.resolution) == hits[j]:
                        cells.append((row, parents))
            if not cells:
                return Completions(m, (), work)
            level[j] = cells
            for i, t in enumerate(parents_on):
                if len(active[t]) > 1:
                    kept = {entry[i] for _, entry in cells}
                    active[t] = {z: active[t][z] for z in sorted(kept)}
        if h < k < m and not _prune(level):
            return Completions(m, (), work)
        candidates = level
    codes = tuple(sorted(sum(bit << x for x, bit in enumerate(row))
                         for row, _ in candidates[axes]))
    return Completions(m, codes, work)
