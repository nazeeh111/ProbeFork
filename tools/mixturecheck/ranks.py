"""Conditional counts and inverse rank from a high-to-low binary comparison."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from random import Random

from probefork import Mixture

from . import ARMS, RULES, check, rejects, slices, total, zone


@lru_cache(maxsize=1024)
def histogram(t, fixed, value, limit):
    """Count compatible tag strings below limit by weight, using a digit recurrence."""
    check(0 <= limit <= 1 << t and value & ~fixed == 0, "invalid interval")
    layer = {(0, limit == (1 << t)): 1}
    for j in reversed(range(t)):
        permitted = (value >> j & 1,) if fixed >> j & 1 else (0, 1)
        x = limit >> j & 1
        nxt = {}
        for (weight, smaller), copies in layer.items():
            for y in permitted:
                if smaller or y <= x:
                    key = weight + y, smaller or y < x
                    nxt[key] = nxt.get(key, 0) + copies
        layer = nxt
    return tuple((w, n) for (w, less), n in layer.items() if less)


class Cylinder:
    """Six permanent bits per arm. Ordered tag words are counted separately."""

    def __init__(self, t, threshold, rule, arm):
        self.t = t
        self.threshold = threshold
        self.e = 5 + t
        self.arm = arm
        self.m = self.e + int(arm != "base")
        self.data = {}
        for region, rows in enumerate(slices(rule)):
            for parity in (0, 1):
                support = []
                for site, a, b in rows:
                    y = (a ^ parity, b ^ parity, 0)[ARMS.index(arm)]
                    support.append((site, a ^ parity, site | (y << 5)))
                self.data[region, parity] = tuple(sorted(support))

    def compatible(self, mask, value):
        return {
            key: tuple(row for row in rows if row[2] & mask == value)
            for key, rows in self.data.items()
        }

    def _pack(self, history):
        mask = value = fixed = tag = 0
        for j, x in history:
            if 5 <= j < self.e:
                fixed |= 1 << (j - 5)
                tag |= x << (j - 5)
            else:
                bit = min(5, j)
                mask |= 1 << bit
                value |= x << bit
        return mask, value, fixed, tag

    def branches(self, history):
        mask, value, fixed, tag = self._pack(history)
        rows = self.compatible(mask, value)
        positives = [0] * 6
        weighted = count = 0
        for weight, repeat in histogram(self.t, fixed, tag, 1 << self.t):
            active = rows[zone(weight, self.threshold), weight & 1]
            count += repeat * len(active)
            weighted += repeat * len(active) * (weight - tag.bit_count())
            for j in range(6):
                positives[j] += repeat * sum(w >> j & 1 for _, _, w in active)
        free = self.t - fixed.bit_count()
        check(not free or weighted % free == 0, "tag divisibility")
        choices = {}
        used = dict(history)
        for j in range(self.m):
            if j in used:
                continue
            high = weighted // free if 5 <= j < self.e else positives[min(5, j)]
            choices[j] = count - high, high
        return count, choices

    def rank_word(self, name, history=()):
        """Count earlier tags, then earlier compatible names at this exact tag."""
        check(type(name) is int and 0 <= name < 1 << (self.e + 1), "out-of-range name", name)
        z = (name >> 5) % (1 << self.t)
        mask, value, fixed, tag = self._pack(history)
        check(z & fixed == tag, "wrong tag")
        rows = self.compatible(mask, value)
        earlier = sum(
            n * len(rows[zone(w, self.threshold), w & 1])
            for w, n in histogram(self.t, fixed, tag, z)
        )
        w = z.bit_count()
        for i, (site, a, y) in enumerate(rows[zone(w, self.threshold), w & 1]):
            if (site, a) == (name & 31, name >> self.e):
                word = site | (z << 5) | ((y >> 5) << self.e)
                return earlier + i, word
        raise AssertionError(("name outside reference cylinder", name, history))

    def report(self, hist, report):
        n, branches = self.branches(hist)
        check(n > 0 and report.size == n, "wrong survivor count")
        check(report.mask == sum(1 << j for j, _ in hist), "wrong certificate mask")
        check(report.bits == sum(b << j for j, b in hist), "wrong certificate answers")
        split = next((j for j, pair in branches.items() if min(pair)), None)
        if split is not None:
            check(report.verdict == "unresolved" and report.separator == split, "separator")
            check(len(report.witnesses) == 2, "missing unresolved witness")
            for x, name in enumerate(report.witnesses):
                rank, _ = self.rank_word(name, (*hist, (split, x)))
                check(rank == 0, "witness not first in its branch")
        else:
            check(report.separator is None, "unexpected separator")
            check(report.verdict == ("ambiguous" if n > 1 else "identified"), "terminal verdict")
            ranks = [self.rank_word(name, hist)[0] for name in report.witnesses]
            check(ranks == list(range(n)), "incomplete positive report")


def inspect(model, ref, hist, seed, *, small=False):
    size, choices = ref.branches(hist)
    check(model.count(iter(hist)) == size, "conditional count", hist)
    if not size:
        for fn in (model.prove, model.branches):
            rejects(fn, hist)
        rejects(model.sample, seed, hist)
        rejects(model.unrank, 0, hist)
        return {"impossible": 1}
    check(model.branches(hist) == choices, "conditional forecasts", hist)
    report = model.prove(hist)
    check(model.verify(tuple(reversed(hist)), report, budget=len(hist)), "verification")
    ref.report(hist, report)
    sample = model.sample(seed, iter(hist))
    check(ref.rank_word(sample, hist)[0] == Random(seed).randrange(size), "seed replay")
    ranks = range(size) if small else sorted({0, size // 3, size // 2, size - 1})
    for index in ranks:
        name = model.unrank(index, hist)
        rank, word = ref.rank_word(name, hist)
        check(rank == index and word == model.word(name), "inverse rank or raw word")
        check(all(model.read(name, j) == (word >> j & 1) for j in range(model.m)), "bit readings")
    rejects(model.unrank, size, hist)
    return {"histories": 1, "ranks": len(ranks), "branches": len(choices), report.verdict: 1}


def run():
    summary = Counter()
    for rule in RULES:
        for t, b in ((1, 0), (2, 2), (32, 16), (32, 0), (32, 32), (66, 31)):
            n = total(t, b, rule)
            for arm in ARMS:
                model = Mixture(t + 2, arm, b, rule == "union")
                ref = Cylinder(t, b, rule, arm)
                check((model.n, model.e, model.m) == (n, ref.e, ref.m), "dimensions")
                summary.update(inspect(model, ref, (), 907, small=t <= 2))
                for w in sorted({0, max(b - 1, 0), b, min(b + 1, t), t}):
                    positions = list(range(t))
                    Random(103 + w).shuffle(positions)
                    z = sum(1 << j for j in positions[:w])
                    raw = ref.data[zone(w, b), w & 1]
                    site, a, _ = raw[(17 + w) % len(raw)]
                    name = (a << ref.e) | (z << 5) | site
                    _, word = ref.rank_word(name)
                    tests = list(range(ref.m))
                    Random(59 + w).shuffle(tests)
                    if arm != "base":
                        tests.remove(ref.e)
                        tests.insert(0, ref.e)
                    answers = tuple((j, word >> j & 1) for j in tests)
                    for h in sorted({2, ref.m // 2, ref.m - 3, ref.m}):
                        summary.update(inspect(model, ref, answers[:h], 311 + w))
                impossible = tuple((j, int(j == 0)) for j in range(5))
                summary.update(inspect(model, ref, impossible, 0))
    return dict(summary)
