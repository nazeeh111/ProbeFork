"""Rebuild row signatures, matched histograms, split isolation and feature support from stored bit tables."""

import hashlib
import json
from collections import Counter

from experiments.native import inputs

from .base import DATA, T, binary, check, np, pin, records, spec


def digest(z):
    return hashlib.sha256(json.dumps(z, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tab(cols, n):
    words = [sum(((c >> i) & 1) << j for j, c in enumerate(cols)) for i in range(n)]
    classes = [sum(1 << k for k, z in enumerate(words) if w == z) for w in words]
    D = sorted(sorted((x ^ y).bit_count() for x in words) for y in words)
    return classes, digest([len(cols), D])


def test_family(cols, n, slot):
    parsed = {arm: tab(values, n) for arm, values in cols.items()}
    old, left, right, ctrl = [parsed[k][0] for k in ("base", "left", "right", "control")]
    assert left == right and old == ctrl and left != old
    assert all(a & o == a for a, o in zip(left, old))
    for k in ("left", "right", "control"):
        assert cols[k][:slot] + cols[k][slot + 1 :] == cols["base"]
    assert cols["left"][slot] not in (cols["right"][slot], (1 << n) - 1 - cols["right"][slot])
    assert cols["left"][slot].bit_count() == cols["control"][slot].bit_count()

    # The common columns are identical. Counting every observed 2x2 pair including
    # the changed slot, within multiplicity strata, suffices for all comparisons.
    def hist(arm):
        values = cols[arm]
        return Counter(
            (left[i].bit_count(), j, values[slot] >> i & 1, v >> i & 1)
            for i in range(n)
            for j, v in enumerate(values)
        )

    assert hist("left") == hist("right")
    return parsed


def reconstruct(x, columns):
    # Derive the capped context by counting cuts in the explicit row table.
    n = 16
    b = binary(columns, n)
    contexts = np.empty_like(x[..., :3], dtype=int)
    p, m = columns.shape
    for i in range(p):
        for j in range(m):
            counts = []
            excess = 0
            for k in (False, True):
                branch = b[i, b[i, :, j] == k]
                words = {row.tobytes() for row in branch}
                cuts = []
                for a in branch.T:
                    if a.min() != a.max():
                        cuts.append((a ^ a[0]).tobytes())
                counts.append(len(words))
                excess += len(cuts) - len(set(cuts))
            contexts[i, j] = [*sorted(counts), excess]
    np.testing.assert_array_equal(np.sort(x[..., 2:4] * 16, -1), contexts[..., :2])
    np.testing.assert_array_equal(
        ((x[..., 18:20] - x[..., 20:22]) * m).round().sum(-1), contexts[..., 2]
    )
    return contexts


def feature(rows, name, train):
    n = rows[0]["n"]
    columns = np.array([r["columns"][a] for r in rows for a in T], np.uint32)
    p, m = columns.shape
    x, mask = inputs(n, columns, 3)
    assert mask.all()
    restricted = x[..., [*range(20), 32, 33]]
    assert np.array_equal(restricted[::2], restricted[1::2]), name
    un = (x[::2] != x[1::2]).any(-1)
    report = {
        "root_actions": len(rows) * m,
        "full_arm_diff": un.sum(),
        "full_systems_differ": un.any(1).sum(),
        "same_restricted": len(rows),
    }
    if n != 16:
        return report
    context = reconstruct(x, columns)
    for cap in [1, 3, None]:
        v = context[..., 2]
        if cap is not None:
            v = v.clip(max=cap)
        diff = v[::2] != v[1::2]
        report[f"cap_{cap}"] = {
            "actions_different": diff.sum(),
            "systems_different": diff.any(1).sum(),
        }
    short = context[..., :2]
    rich = context.copy()
    rich[..., 2] = rich[..., 2].clip(max=3)
    for key, batch in [("short", short), ("rich", rich), ("restricted", restricted), ("full", x)]:
        keys = [record.tobytes() for record in batch.reshape(-1, batch.shape[-1])]
        if name == "matched":
            train[key] = set(keys)
        overlap = sum(r in train[key] for r in keys)
        report["train_root_" + key] = {
            "hits": overlap,
            "total": len(keys),
            "unique": len(set(keys)),
        }
    return report


def main():
    summary = spec("results/audit/datasets.json")
    systems = set()
    invariants = set()
    counters = Counter()
    repeated = Counter()
    train = {}
    features = {}
    hashes = {}
    for name, config in sorted(summary["cohorts"].items(), key=lambda it: it[0] != "matched"):
        file = DATA / (name + ".jsonl.gz")
        hashes[name] = pin(file)
        assert hashes[name] == config["sha256"]
        rows = records(name)
        assert len(rows) == config["systems"]
        for i, r in enumerate(rows):
            n = r["n"]
            c = r["columns"]
            assert r["id"] == f"{name}-{i:05d}"
            if "family" in r:
                parsed = test_family(c, n, r["family"]["slot"])
                pan = r["family"]["base"]
                counters["families"] += 1
                if parsed["left"][1] == parsed["right"][1]:
                    repeated[name] += 1
            else:
                parsed = {"random": tab(c["random"], n)}
                pan = r["panel"]
            inv = {k: t[1] for k, t in parsed.items()}
            assert inv == r["invariants"] and invariants.isdisjoint(inv.values())
            invariants.update(inv.values())
            system = digest(
                [
                    pan["apparatus"],
                    sorted(
                        pan["hypotheses"],
                        key=lambda v: json.dumps(v, sort_keys=True, separators=(",", ":")),
                    ),
                ]
            )
            assert r["system"] == system and system not in systems
            systems.add(system)
            counters.update(systems=1, panels=len(c), bits=sum(len(t) * n for t in c.values()))
        if "family" in rows[0]:
            features[name] = feature(rows, name, train)
        print(name, len(rows), flush=True)
    counters.update(unique_systems=len(systems), unique_invariants=len(invariants))
    for k, v in summary["totals"].items():
        assert counters[k] == v
    assert features["matched"]["cap_1"]["systems_different"] == 547
    assert features["validation"]["cap_1"]["systems_different"] == 38
    assert features["matched"]["cap_3"]["systems_different"] == 1049
    assert features["validation"]["cap_3"]["systems_different"] == 83
    assert features["matched"]["cap_3"]["actions_different"] == 1693
    assert features["matched"]["cap_None"]["actions_different"] == 1777
    check(
        "design",
        dict(
            hash=hashes,
            totals=dict(counters),
            same_invariant_siblings=dict(repeated),
            features=features,
        ),
    )


if __name__ == "__main__":
    main()
