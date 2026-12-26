"""Exact optimization-seed and population means from individual priority runs."""

from collections import defaultdict
from fractions import Fraction as Q
from math import factorial

import numpy as np

from . import SEEDS, VARY, require

FIELDS = ("success", "opening", "purchases", "optimal", "switch", "both", "slot")
EXPECTED = {
    "paired": 192,
    "equal": 96,
    "different": 96,
    "named": 1520640,
    "single": 256,
    "circuit": 128,
    "optics": 128,
    **{d + "-" + s: 64 for d in VARY for s in ("mechanism", "structure")},
}


def tally(chunk, compressed):
    """Reduce all identical priority traces once per arm, then join by common order."""
    g = chunk.cases
    traces, position = compressed["traces"], compressed["positions"]
    p = factorial(g.m)
    multiple = 2 if chunk.paired else 1
    shape = (len(position), len(g.ids), len(FIELDS))
    rows = np.zeros(shape, dtype=np.int64)
    for i, indices in enumerate(position.T):
        unit = rows[:, i // multiple]
        ids, back = np.unique(indices, return_inverse=True)
        first, wins, paid = traces[ids].transpose(2, 0, 1)
        bound = g.forced[i, first]
        require(
            (wins <= bound).all() and (paid >= g.n).all() and (paid <= 3 * g.n).all(),
            "impermissible scores",
        )
        opt = bound == g.forced[i].max()
        for j, v in enumerate((wins, bound, paid, opt)):
            unit[:, j] += v.sum(axis=-1, dtype=np.int64)[back]
        if not chunk.paired:
            continue
        unit[:, 6] += (first == g.m - 1).sum(axis=-1)[back]
        if i % 2 == 0:
            left, opens, ok = back, first, opt
            continue
        labels, pair = np.unique(left * len(ids) + back, return_inverse=True)
        a, b = divmod(labels, len(ids))
        switch = opens[a] != first[b]
        both = ok[a] & opt[b]
        require(not (both & ~switch).any(), "both openings optimal on a common move")
        unit[:, 4] = switch.sum(axis=-1)[pair]
        unit[:, 5] = both.sum(axis=-1)[pair]
    denom = p * np.array([multiple * g.n] * 3 + [multiple, 1, 1, multiple], np.int64)
    return rows, denom


def slices(cohort, strata):
    yield cohort, np.ones(len(strata), bool)
    if cohort == "paired":
        for t in ("equal", "different"):
            yield t, strata == t
    if cohort in VARY:
        yield "single", np.ones(len(strata), bool)
        for t in ("mechanism", "structure"):
            yield cohort + "-" + t, strata == t


def combine(parts):
    """Accumulate weighted integer sums within size and divide after joining sizes."""
    buffers = defaultdict(list)
    for part in parts:
        cohort = part["key"].split("-")[0]
        names = part["names"].tolist()
        columns = len(FIELDS) if part["paired"] else 4
        for name, idx in slices(cohort, part["strata"]):
            if idx.any():
                weights = part["weights"][idx]
                block = part["totals"][:, idx, :columns]
                subtotal = (weights[None, :, None] * block).sum(axis=1, dtype=np.int64)
                buffers[name].append(
                    (names, int(weights.sum()), subtotal, part["denominators"][:columns])
                )
    outputs = {}
    for name, blocks in buffers.items():
        labels = blocks[0][0]
        require(all(keys == labels for keys, *_ in blocks), "inconsistent names")
        mass = sum(z[1] for z in blocks)
        # Keep the normalization by number of hidden labels inside each size.
        rates = {}
        for k, label in enumerate(labels):
            rates[label] = {
                field: sum(Q(int(num[k, j]), int(den[j])) for _, _, num, den in blocks) / mass
                for j, field in enumerate(FIELDS[: len(blocks[0][3])])
            }
        outputs[name] = (mass, rates)
    require({k: v[0] for k, v in outputs.items()} == EXPECTED, "population accounting")
    return outputs


def records(groups, *, pooled):
    for key, (mass, rows) in groups.items():
        slots = defaultdict(list)
        for label, values in rows.items():
            mode, seed, pool = label.split(":") if ":" in label else (label, "", "")
            if not pooled:
                yield key, mass, mode, pool, seed, values
            else:
                slots[mode, pool].append(values)
        for (mode, pool), items in slots.items():
            n = len(items)
            require(n == (len(SEEDS) if pool else 1), "missing policy")
            yield key, mass, mode, pool, "", {k: sum(x[k] for x in items) / n for k in items[0]}
