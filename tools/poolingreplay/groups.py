"""Assemble signed public response words and solve every forced first purchase."""

from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np

from tools.bindingreplay.geometry import (
    Cases,
    batches,
    batches_by_size,
    exhaustive,
    static,
    verify_menu,
)
from tools.bindingreplay.population import load, orbit_check

from . import VARY, require
from .inputs import pair_records, panels


@dataclass
class Chunk:
    key: str
    cases: Cases
    strata: tuple[str, ...]

    @property
    def paired(self):
        return len(self.cases.words) == 2 * len(self.cases.ids)

    @property
    def cohort(self):
        return self.key.split("-")[0]

    def check(self):
        g = self.cases
        require(len(g.weights) == len(self.strata) == len(g.ids), "strata")
        require(g.arms == len(g.ids) * (2 if self.paired else 1), "arm count")
        require(self.paired == (self.cohort not in VARY), "unexpected pair status")
        if self.paired:
            # Check all closed-form values including tie costs independently.
            g.bounds()
        else:
            n = g.count
            last = np.where(n < 3, n, g.h > 0)
            f = last.sum(axis=-1)
            one = n.sum(axis=-1)
            active = np.all(n > 0, axis=-1)
            value = np.where(one == 1, 1, np.where(active, f, -1)).max(axis=2)
            require(np.array_equal(value.sum(axis=-1), g.forced), "analytic value", self.key)
            tests = one + np.where(n > 1, n, 0).sum(axis=-1)
            allowed = active & (f == value[:, :, None, :])
            pay = np.where(one == 1, 0, np.where(allowed, tests, 1000)).min(axis=2)
            require(np.array_equal(g.n + pay.sum(axis=-1), g.cost), "analytic charges", self.key)
        return self


def combine(ids, weights, records):
    fields = zip(*records, strict=True)
    return Cases(
        np.array(ids, np.int32), np.asarray(weights, np.int64), *(np.asarray(x) for x in fields)
    )


def pilot():
    # Read only the public training inputs. The pilot never enters another cohort.
    samples = [(i, p) for i, p in enumerate(load(5)) if p.n == 16][:8]
    g = combine(
        [i for i, _ in samples],
        [p.weight for _, p in samples],
        [v for _, pair in samples for v in verify_menu(pair)],
    )
    return Chunk("pilot", g, ("fit",) * 8).check()


def single_case(words, m):
    marks, _, _ = batches(words, m)
    count, h, third, fixed = static(words, m, marks)
    forced, charged, optional = zip(*exhaustive(words, m), strict=True)
    return words, count, h, third, fixed, forced, np.negative(charged), np.negative(optional)


def challenges():
    source = list(pair_records())
    for offset in range(0, 192, 16):
        part = source[offset : offset + 16]
        g = combine(
            range(offset, offset + 16), [1] * 16, [v for pair, _ in part for v in verify_menu(pair)]
        )
        optimum = g.forced.max(axis=1).reshape(-1, 2)
        require(np.array_equal(optimum, np.array([v for _, v in part])), "stored optimum")
        labels = tuple("equal" if x == y else "different" for x, y in optimum)
        yield Chunk(f"paired-{offset // 16:02}", g, labels).check()
    require(sum(x == y for _, (x, y) in source) == 96, "stratum weights")
    used = set()
    for kind in VARY:
        population = list(panels(kind, used))
        for i in range(0, 128, 32):
            part = population[i : i + 32]
            single = combine(range(i, i + 32), [1] * 32, [single_case(item, 7) for item, _ in part])
            yield Chunk(f"{kind}-{i // 32:02}", single, tuple(t for _, t in part)).check()
    for g in batches_by_size(6, prior=False):
        yield Chunk(f"named-{g.n}", g, (str(g.n),) * len(g.ids)).check()


def geometry():
    """No fitted inputs are loaded by this standalone diagnostic."""
    output = {}
    for chunk in challenges():
        g = chunk.cases
        bounds = g.bounds() if chunk.paired else None
        output[chunk.key] = {
            "arms": g.arms,
            "tests": g.m,
            "names": g.n,
            "mass": int(g.weights.sum()),
            "strata": {s: chunk.strata.count(s) for s in set(chunk.strata)},
            "optimum": str(
                Q(bounds["free"], bounds["denominator"])
                if bounds
                else Q(int(g.forced.max(1).sum()), g.arms * g.n)
            ),
            "common": str(Q(bounds["shared"], bounds["denominator"])) if bounds else None,
        }
    return dict(by_chunk=output, six_test_orbits=orbit_check(load(6)))


if __name__ == "__main__":
    import json
    from . import pin

    pin()
    print(json.dumps(geometry(), sort_keys=True, indent=2))
