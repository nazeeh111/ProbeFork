"""Reproduce the small unscored matching screen that preceded PROTOCOL.md."""

from __future__ import annotations

from collections import Counter
from random import Random

from probefork.generate import _candidates

from .devices import DESIGNS, N, require
from .library import build, candidates, choose, response
from .systems import save

# Totals from the original feasibility logs, in the source order. The columns
# are distinct cuts, largest single-observer pool (both summed over draws),
# successful same-observer matches, and matches when changing observers.
PIN_LOG = (
    (579, 188, 0, 0),
    (579, 186, 0, 0),
    (544, 165, 0, 0),
    (1521, 469, 6, 10),
    (1399, 469, 9, 12),
)
XOR_LOG = (
    (679, 200, 2, 5),
    (2455, 419, 12, 12),
    (2396, 380, 12, 12),
    (2981, 383, 12, 12),
    (2542, 376, 12, 12),
)


def projections(lib, keys, rng):
    inputs = [0, *(1 << j for j in range(16)), N - 1, *rng.sample(range(N), 32)]
    rng.shuffle(inputs)
    words = [[response(lib.words[g], v) for g in keys] for v in inputs]
    base, pools = {}, {}
    for mask in rng.sample(range(1, 1 << len(lib.chip.outputs)), 12):
        pool = {}
        for v, values in zip(inputs, words, strict=True):
            c = sum(((w & mask).bit_count() & 1) << i for i, w in enumerate(values))
            if c and c != N - 1:
                k = min(c, (N - 1) ^ c, key=lambda x: (x.bit_count(), x))
                pool.setdefault(k, (v, mask))
                base.setdefault(k, (v, mask))
        pools[mask] = pool
    return base, pools


def run(folder):
    records = []
    for index, name in enumerate(DESIGNS):
        lib = build(name)
        for mode, source, start, draws, logs in (
            ("pins", candidates, 100 * index, 16, PIN_LOG),
            ("parity", projections, 600 + 200 * index, 12, XOR_LOG),
        ):
            counts = Counter()
            for seed in range(start, start + draws):
                rng = Random(seed)
                groups, _ = choose(rng, lib)
                base, pools = source(lib, groups, rng)
                hits = any(
                    next(_candidates(rng, 16, 6, base, pool), None) for pool in pools.values()
                )
                any_mask = next(_candidates(rng, 16, 6, base, base), None) is not None
                values = dict(
                    cuts=len(base),
                    largest=max(map(len, pools.values())),
                    same=hits,
                    unrestricted=any_mask,
                )
                counts.update(values)
                records.append(dict(design=name, regime=mode, seed=seed, **values))
            require(
                tuple(counts[k] for k in ("cuts", "largest", "same", "unrestricted"))
                == logs[index],
                "different pilot result",
            )
            print(name, mode, counts["same"], "of", draws, "matched", flush=True)
    save(folder / "pilot.json", records)
