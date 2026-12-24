"""Verify the training catalog and compare its two kinds of matching.

Only the fixed census table, protocol and archived numerical arrays are
inputs. The replacement sampling is checked by combinatorial unranking.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np

from tools import check_census as census

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "results/strict"
CENSUS = ROOT / "results/census"
SEEDS = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069)
MODES = ("together", "apart", "paired", "restricted", "replaced")
PROTOCOL = "b04edbdb789b95d05c4fca538d3f00e02c28abd4028a8e3f217b2ac4dd318e8e"
RECORDED = "aad4eb61034ba26156869ba0520f78f246bddb21be2ce30c5b95859725290962"
SOURCES = {
    "strict/train.py": "b81be2f193fc42672b94e5400ca4dd999a72f44545924a5ee95ebb75cc180724",
    "strict/data.py": "4bd066df1216d70cb34ed6602cddfc9519361c23c04374caddf42b78acd599ec",
    "train.py": "30b1ccf616f66e61f95e724bff1bde312b6db59156048628f3dc6dc0efefc784",
    "smol.py": "d89f6fcea76a32529a148b804874a3d7d9597f25c6406e132098bbe310ce90e0",
    "kernels.cpp": "27c8772e58947fbca1cfee57f9bcd076c9b138d73e429662e50e3f79bea7f455",
}
require = census.require


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    require(digest(CENSUS / "population.tsv") == RECORDED, "census rows changed")
    for name, pin in {**SOURCES, "strict/PROTOCOL.md": PROTOCOL}.items():
        require(digest(ROOT / "experiments" / name) == pin, f"training source drift in {name}")
    return census.read_population(CENSUS)


def arrays(path, schema):
    with np.load(path, allow_pickle=False) as stream:
        require(sorted(stream.files) == sorted(schema), f"wrong archive keys in {path.name}")
        out = {key: stream[key] for key in schema}
    for key, (shape, dtype) in schema.items():
        value = out[key]
        require(value.shape == shape and value.dtype == np.dtype(dtype), f"invalid {key}")
        require(np.isfinite(value).all(), f"nonfinite {key}")
    return out


def unrank(n, k, rank):
    """The number of k-subsets with smallest element i is C(n-i-1,k-1)."""
    selected = set()
    for i in range(n):
        if not k:
            break
        block = comb(n - i - 1, k - 1)
        if rank < block:
            selected.add(i)
            k -= 1
        else:
            rank -= block
    require(rank == k == 0, "bad completion rank")
    return selected


def decode(s):
    ordered = tuple(sorted(census.bits(s), key=lambda w: (w % 16, w // 16)))
    require(len(ordered) == 16, "rank of word collection")
    return ordered


def column_masks(words):
    return tuple(sum(1 << i for i, word in enumerate(words) if word & (1 << j)) for j in range(5))


def replacement(x, y, rng):
    base = tuple(w % 16 for w in x)
    require(base == tuple(w % 16 for w in y), "old words differ")
    sizes = Counter(base)
    singles = sorted(v for v, count in sizes.items() if count == 1)
    require(max(sizes.values()) == 2, "no old ambiguity")
    counts = [sum(w >= 16 and w % 16 in singles for w in arm) for arm in (x, y)]
    require(counts[0] == counts[1], "different balance among singleton cases")
    k = counts[0]
    ranks = rng.choice(comb(len(singles), k), size=2, replace=False)
    out = []
    for rank in ranks:
        high = {singles[i] for i in unrank(len(singles), k, int(rank))}
        candidate = tuple(w if sizes[w % 16] == 2 else w % 16 + 16 * (w % 16 in high) for w in x)
        require(
            len(set(candidate)) == 16
            and sum(u >= 16 for u in candidate) == sum(u >= 16 for u in x),
            "refinement or marginal changed",
        )
        out.append(candidate)
    require(out[0] != out[1], "completion selected twice")
    return tuple(out)


def training_population(folder):
    data = arrays(
        folder / "population.npz",
        {
            "strict": ((1560, 2, 5), "u4"),
            "replaced": ((1560, 2, 5), "u4"),
            "weights": ((1560,), "u4"),
            "support": ((1560, 2), "u4"),
        },
    )
    rng = np.random.Generator(np.random.PCG64(20261220))
    groups = {"strict": [], "replaced": []}
    cases = [r for r in inputs() if r[0] == 16]
    for i, (_, w, a, b, _, _) in enumerate(cases):
        require(data["support"][i].tolist() == [a, b] and data["weights"][i] == w, "wrong pair")
        original = decode(a), decode(b)
        altered = replacement(*original, rng)
        for label, arms in (("strict", original), ("replaced", altered)):
            require(
                [list(column_masks(v)) for v in arms] == data[label][i].tolist(),
                f"wrong physical row order or menu {label} {i}",
            )
            groups[label].append(arms)
    require(len(cases) == 1560 and data["weights"].sum() == 161280, "wrong population")
    # Training features use sets of full words, independently of row ordering.
    words = {name: np.array(val, dtype=np.uint32) for name, val in groups.items()}
    return data, words


def geometry(a, b):
    """Check indexed profiles, named witnesses, and optimal openings separately."""
    pair, profile, named = True, True, True
    for mask in range(32):
        u, v = (Counter(w & mask for w in group) for group in (a, b))
        if mask.bit_count() <= 2 and u != v:
            pair = False
        if sorted(u.values()) != sorted(v.values()):
            profile = False
        if named and any(
            (u[x & mask] == 1) != (v[y & mask] == 1) for x, y in zip(a, b, strict=True)
        ):
            named = False
    q = [census.optimum(sum(1 << w for w in arm)) for arm in (a, b)]
    left, right = q
    loss = max(left) + max(right) - max(x + y for x, y in zip(left, right, strict=True))
    return dict(
        labeled_pairs=pair,
        all_profiles=profile,
        named=named,
        disjoint=loss > 0,
        matched=pair and profile,
        matched_and_disjoint=pair and profile and loss > 0,
        total=1,
    ), q


def audit(folder):
    records = inputs()
    data, _ = training_population(folder)
    require(len(records) == 3338, "record count")
    counts = {name: Counter() for name in ("strict_all", "strict_16", "replaced_16")}
    unweighted = {name: Counter() for name in counts}
    ix = 0
    for n, w, x, y, u, v in records:
        a, b = (tuple(sorted(census.bits(s), key=lambda k: (k % 16, k // 16))) for s in (x, y))
        require(len(a) == len(b) == n, "size disagreement")
        check, qs = geometry(a, b)
        require(check["matched_and_disjoint"] and qs == [u, v], "invalid census task")
        entries = {"strict_all": check}
        if n == 16:
            new = data["replaced"][ix].tolist()
            p, q = [
                tuple(sum(((col >> i) & 1) << j for j, col in enumerate(cols)) for i in range(n))
                for cols in new
            ]
            other, _ = geometry(p, q)
            other.update(both_original={p, q} == {a, b}, any_original=bool({p, q} & {a, b}))
            entries.update(strict_16=check, replaced_16=other)
            ix += 1
        for label, m in entries.items():
            counts[label].update({k: int(r) * w for k, r in m.items()})
            unweighted[label].update({k: int(r) for k, r in m.items()})
    require(
        counts["strict_all"]["total"] == 356352 and counts["strict_16"]["total"] == 161280,
        "incomplete full population",
    )
    return dict(
        protocol=PROTOCOL,
        census=RECORDED,
        population=digest(folder / "population.npz"),
        weighted=counts,
        representatives=unweighted,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    print(json.dumps(audit(p.parse_args().folder), indent=2, sort_keys=True))
