"""Reconstruct every optical bit and test all study exclusion and planning rules.

This checker uses Gaussian-integer amplitudes, full unwrapped displacement
counts, and response words. Only the Python standard library is needed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from functools import cache
from hashlib import sha256
from itertools import combinations
import json

from .common import (
    COHORTS,
    PROTOCOL,
    ROOT,
    SOURCE,
    canonical,
    digest,
    get_pins,
    object_hash,
    records,
    require,
)


def words(columns, n=16):
    require(all(type(c) is int and 0 <= c < 1 << n for c in columns), "out-of-range measurement")
    return tuple(sum(((c >> i) & 1) << j for j, c in enumerate(columns)) for i in range(n))


def identity(columns, n=16):
    signatures = words(columns, n)
    hamming = sorted(sorted((x ^ y).bit_count() for x in signatures) for y in signatures)
    return object_hash([len(columns), hamming])


def key(panel):
    return object_hash([panel["apparatus"], sorted(panel["hypotheses"], key=canonical)])


def past(folder):
    """Rebuild every old fingerprint from the original matrix and apparatus."""
    identifiers, fingerprints = set(), set()
    paths = []
    for domain, count in (("datasets", 16), ("contexts/data", 4), ("contexts/challenge", 2)):
        files = sorted((ROOT / "results" / domain).glob("*.jsonl.gz"))
        require(len(files) == count, "prior population roster")
        paths.extend(files)
    log = json.loads((folder / "cohorts.json").read_text())
    require(
        log["protocol"] == PROTOCOL
        and log["inputs"] == {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        "earlier archive identities",
    )
    seen = 0
    matrices = 0
    for f in paths:
        for row in records(f):
            seen += 1
            for part in row.get("contexts", {"ordinary": row}).values():
                matrix = part["columns"]
                panel = part["family"]["base"] if "family" in part else part["panel"]
                k = key(panel)
                require(k == row["system"], "earlier system identity")
                identifiers.add(k)
                projected = {arm: identity(cols, row["n"]) for arm, cols in matrix.items()}
                require(projected == part["invariants"], "earlier fingerprint mismatch")
                fingerprints.update(projected.values())
                matrices += len(projected)
    require(log["earlier"] == seen == 9680, "old system count")
    return (
        identifiers,
        fingerprints,
        dict(
            prior_archives=len(paths),
            prior_records=seen,
            prior_matrices=matrices,
            prior_systems=len(identifiers),
            prior_invariants=len(fingerprints),
        ),
    )


def verify_masks(base, kind):
    structural = kind == "homometric"
    r = 4 if structural else 2
    require(
        base["domain"] == "optics" and base["apparatus"] == {"radius": r, "period": 4},
        "unexpected apparatus",
    )
    masks = []
    for record in base["hypotheses"]:
        require(
            all(w == 1 and abs(x) <= r and abs(y) <= r for x, y, w in record["sites"]),
            "wrong mask grid",
        )
        sites = frozenset((x, y) for x, y, _ in record["sites"])
        require(len(sites) == len(record["sites"]), "duplicate aperture")
        masks.append(sites)
    require(len(set(masks)) == len(masks) == 16, "wrong optical library")
    sizes = {len(s) for s in masks}
    require(
        sizes == {12} if structural else len(sizes) == 1 and sizes <= {6, 7, 8}, "unexpected area"
    )
    diff = defaultdict(list)
    for mk in masks:
        distances = Counter((x - i, y - j) for x, y in mk for i, j in mk)
        diff[tuple(sorted(distances.items()))].append(mk)

    def normalize(sites):
        origin = min(sites)
        return frozenset((x - origin[0], y - origin[1]) for x, y in sites)

    twins = 0
    for group in diff.values():
        if len(group) == 1:
            continue
        require(len(group) == 2, "extra collision in full optical signature")
        a, b = group
        inverted = frozenset((-x, -y) for x, y in b)
        if structural:
            require(
                normalize(a) not in (normalize(b), normalize(inverted)), "trivial homometric pair"
            )
        else:
            require(a == inverted, "inversion pair missing")
        twins += 1
    require(2 <= twins <= 4, "planted twin count")
    return masks, twins


def measure(masks, detector, polarity, old):
    u, v = detector["u"], detector["v"]
    ref = complex(*detector["ref"])
    require(0 <= u < 4 and 0 <= v < 4 and (u or v) and polarity in (0, 1), "detector index")
    require(
        (ref == 0) == old and ref.real * ref.imag == 0 and abs(ref) <= 3, "reference configuration"
    )
    threshold = detector["cut"] + 0.5
    wave = (1, -1j, -1, 1j)
    mask = 0
    for i, coords in enumerate(masks):
        z = ref + sum(wave[(x * u + y * v) % 4] for x, y in coords)
        energy = (z * z.conjugate()).real
        mask |= (int(energy > threshold) ^ polarity) << i
    return mask


def partition(data):
    return tuple(tuple(i for i, x in enumerate(data) if x == v) for v in dict.fromkeys(data))


def validate_pair(cols, k):
    require(set(cols) == {"base", "left", "right", "control"}, "wrong arm labels")
    baseline = cols["base"]
    require(len(baseline) == 6 and 0 <= k <= 6, "wrong base design")
    for arm, c in cols.items():
        if arm == "base":
            continue
        require(c[:k] + c[k + 1 :] == baseline and len(c) == 7, "more than one experiment changed")
        cuts = {min(x, 65535 - x) for x in c}
        require(0 not in cuts and len(cuts) == 7, "redundant measurements")
    x, y, z = (cols[a][k] for a in ("left", "right", "control"))
    require(
        x.bit_count() == y.bit_count() == z.bit_count() and x not in (y, 65535 - y),
        "changed marginal",
    )
    old = partition(words(baseline))
    items = words(cols["left"]), words(cols["right"])
    refined = partition(items[0])
    require(
        refined == partition(items[1])
        and len(refined) > len(old) == len(partition(words(cols["control"])))
        and old == partition(words(cols["control"])),
        "equivalence classes differ",
    )
    require(
        any(sum(x >> i & 1 for i in block) != sum(y >> i & 1 for i in block) for block in old),
        "just permuting old classes",
    )
    sizes = {i: len(s) for s in refined for i in s}
    for j, h in combinations(range(7), 2):
        cells = [
            Counter((sizes[i], (c >> j) & 1, (c >> h) & 1) for i, c in enumerate(sample))
            for sample in items
        ]
        require(cells[0] == cells[1], "stratified joint law")
    return len(refined) - len(old)


def optical(row, name):
    family = row["family"]
    base = family["base"]
    masks, ties = verify_masks(base, name)
    ordinary = [
        measure(masks, q, p, True) for q, p in zip(base["probes"], base["invert"], strict=True)
    ]
    panels = {"base": ordinary}
    slot = family["slot"]
    for side, (probe, inv) in family["arms"].items():
        c = measure(masks, probe, inv, False)
        panels[side] = ordinary[:slot] + [c] + ordinary[slot:]
    require(row["columns"] == panels, "reading differs from physical response")
    improvement = validate_pair(panels, slot)
    require(key(base) == row["system"], "incorrect physical system identity")
    require({a: identity(c) for a, c in panels.items()} == row["invariants"], "stale new invariant")
    return ties, improvement


def classical(cols):
    """Fixed subsets by projection. Adaptive counts via full-word recursion."""
    data = words(cols)

    @cache
    def visit(live, remaining):
        if len({data[i] for i in live}) == 1:
            return len(live), len(live)
        if remaining == 0:
            return 0, 0
        entropy = -1
        optimal = 0
        imbalance = 17
        for j in range(7):
            x = tuple(i for i in live if data[i] >> j & 1)
            y = tuple(i for i in live if not (data[i] >> j & 1))
            if not x or not y:
                continue
            i1, e1 = visit(x, remaining - 1)
            i2, e2 = visit(y, remaining - 1)
            optimal = max(optimal, i1 + i2)
            if abs(len(x) - len(y)) < imbalance:
                imbalance = abs(len(x) - len(y))
                entropy = e1 + e2
        return optimal, entropy

    def batch(mask):
        size = Counter(w & mask for w in data)
        full = Counter(data)
        return sum(full[w] == size[w & mask] for w in data)

    result = {}
    for h in (3, 4):
        fixed = max(batch(sum(1 << j for j in tests)) for tests in combinations(range(7), h))
        exact, entropy = visit(tuple(range(16)), h)
        require(max(fixed, entropy) <= exact <= 16, "impossible planner bound")
        result[h] = dict(fixed=fixed, entropy=entropy, exact=exact)
    visit.cache_clear()
    return result


def external(folder):
    """Additional screen against a distinct, post hoc hardware study."""
    paths = ROOT / "tools/netlists/evidence"
    earlier = set()
    prior = set()
    for stem in ("priority_encoder", "add8u_0FP", "add8u_5HQ", "mul8u_1JFF", "mul8u_2AC"):
        for row in records(paths / f"{stem}.jsonl.gz"):
            earlier.add(row["seed"])
            prior.update(identity(v) for v in row["columns"].values())
    details = {}
    for name in COHORTS:
        repeated = 0
        matches = 0
        for row in records(folder / "data" / f"{name}.jsonl.gz"):
            repeated += row["seed"] in earlier
            matches += not prior.isdisjoint(row["invariants"].values())
        details[name] = dict(reused_seed_labels=repeated, colliding_systems=matches)
    return details


def run(folder=SOURCE):
    get_pins()
    old, keys, summary = past(folder)
    catalog = json.loads((folder / "cohorts.json").read_text())
    for name, (start, n) in COHORTS.items():
        source = folder / "data" / f"{name}.jsonl.gz"
        log = catalog["panels"][name]
        require(log["archive"] == digest(source), "optical panel bytes")
        entries = list(records(source))
        require(
            len(entries) == log["rows"] == n and start + n - 1 == log["last"], "new panel sample"
        )
        h = sha256()
        planted = Counter()
        changed = Counter()
        total = Counter()
        with (folder / "reference" / f"{name}.csv").open(newline="") as f:
            reference = list(csv.DictReader(f))
        require(len(reference) == 4 * n, "reference size")
        for i, row in enumerate(entries):
            require(
                (
                    row["domain"],
                    row["kind"],
                    row["mode"],
                    row["seed"],
                    row["id"],
                    row["budget"],
                    row["n"],
                    row["m"],
                )
                == (
                    "optics",
                    "paired",
                    "train" if name == "fresh" else "structure",
                    start + i,
                    f"{name}-{i:05d}",
                    3,
                    16,
                    6,
                ),
                "cohort design",
            )
            require(
                row["system"] not in old and keys.isdisjoint(row["invariants"].values()),
                "duplicate system or Hamming grid",
            )
            old.add(row["system"])
            keys.update(row["invariants"].values())
            twin_count, added = optical(row, name)
            planted[twin_count] += 1
            changed[added] += 1
            h.update(canonical(row) + b"\n")
            for offset, arm in enumerate(("left", "right")):
                answer = classical(row["columns"][arm])
                for b in (3, 4):
                    expected = {"system": i, "arm": arm, "budget": b, "n": 16, **answer[b]}
                    require(
                        {k: str(v) for k, v in expected.items()}
                        == reference[i * 4 + 2 * offset + b - 3],
                        f"shifted reference counts {i}/{arm}/{b}",
                    )
                    total.update(answer[b])
        require(
            h.hexdigest() == log["data"] and log["bits"] == n * 16 * 27, "physical response totals"
        )
        summary[name] = dict(
            archive=log["archive"],
            cells=n * 4,
            bits=log["bits"],
            unique_seeds=n,
            trials=n * 64,
            reference=total,
            paired_masks_per_system={str(k): v for k, v in planted.items()},
            added_classes={str(k): v for k, v in changed.items()},
        )
    summary["hardware_screen"] = external(folder)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
