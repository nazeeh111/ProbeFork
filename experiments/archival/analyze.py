"""Group-weighted estimates with paired resampling of complete blocks and seeds."""

import csv
from io import StringIO

import numpy as np

METHODS = ("initial", "plan", "sample", "hand", "fixed", "entropy", "rollout", "replan",
           "assisted", "public")
DIFFERENCES = (("plan", "initial"), ("sample", "initial"), ("plan", "sample"),
               ("plan", "hand"), ("plan", "rollout"), ("plan", "replan"),
               ("plan", "public"), ("sample", "public"))


def table(records):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for row in records:
        writer.writerow({k: round(float(v), 12) if isinstance(v, float) else v
                         for k, v in row.items()})
    return stream.getvalue().encode()


def draws(rng, count):
    """Multiplicities of each original index in 20,000 replacement draws."""
    ids = rng.integers(0, count, (20000, count))
    return np.stack([(ids == i).sum(1) for i in range(count)], axis=1)


def describe(diff, seeds, groups):
    sample = ((seeds @ diff)*groups).sum(axis=1)/diff.size
    low, high = np.quantile(sample, [.025, .975], method="linear")
    means = diff.mean(axis=0)
    loo = (means.sum()-means)/(len(means)-1)
    return dict(difference=diff.mean(), low=low, high=high,
                omit_low=loo.min(), omit_high=loo.max())


def scores(run, policy):
    labels = ([f"{policy}-{s}" for s in range(26001, 26025)]
              if policy in ("initial", "plan", "sample") else [policy])
    rows = [run["traces"][run["lookup"][label]] for label in labels]
    return [(t["public"].bit_count(), t["assisted"].bit_count(), sum(t["spent"])) for t in rows]


def opportunities(rows, budget):
    limits = [row["runs"][str(budget)]["limits"] for row in rows]
    sizes = [size for row in rows for size in row["minimum"]]
    cost = {name: sum(r[name] for r in limits)
            for name in ("public", "public_cost", "assisted", "assisted_cost",
                         "low", "high", "cheap_low", "cheap_high")}
    possible = sum(size <= budget for size in sizes)
    return dict(worlds=len(sizes), **cost,
                conflict=sum(r["high"] < r["public"] for r in limits),
                cheap_conflict=sum(r["cheap_high"] < r["public"] for r in limits),
                never=sizes.count(8), too_late=sum(budget < size < 8 for size in sizes),
                affordable=possible, foregone=possible-cost["public"])


def build(rows):
    rng = np.random.default_rng(261202)
    summary, contrasts, limits, blocks = [], [], [], []
    for source in ("airfoil", "iras"):
        data = [d for d in rows if d["domain"] == source]
        groups = sorted({d["group"] for d in data})
        membership = np.array([r["group"] for r in data])
        x, y = draws(rng, 24), draws(rng, len(groups))
        rates = {}
        for h in (3, 4):
            meta = dict(domain=source, budget=h, groups=len(groups), designs=len(data))
            limits.append(dict(**meta, **opportunities(data, h)))
            for key in METHODS:
                values = np.array([scores(r["runs"][str(h)], key) for r in data])
                by_group = []
                for group in groups:
                    selected = values[membership == group]
                    by_group.append(selected.mean(axis=0)/32)
                    p, a, c = map(int, selected.sum(axis=(0, 1)))
                    blocks.append(dict(domain=source, budget=h, policy=key, group=group,
                                       designs=len(selected), trials=int(selected.size//3*32),
                                       wins=p, assisted=a, purchases=c))
                rates[h, key] = np.stack(by_group)[:, :, 0].T
                counts = map(int, values.sum(axis=(0, 1)))
                p, a, c = counts
                avg, other, price = np.mean(by_group, axis=(0, 1))
                summary.append(dict(**meta, policy=key, policies=values.shape[1],
                                    trials=int(values.size//3*32), wins=p, assisted=a,
                                    purchases=c, rate=avg, assisted_rate=other, spent=price))
        pairs = [((h, u), (h, v)) for h in (3, 4) for u, v in DIFFERENCES]
        pairs.extend(((4, u), (3, u)) for u in ("plan", "sample"))
        for (h, u), (j, v) in pairs:
            delta = rates[h, u]-rates[j, v]
            contrasts.append(dict(domain=source, left=u, left_budget=h, right=v,
                                  right_budget=j, **describe(delta, x, y)))
    return {f"{k}.csv": table(v) for k, v in (
        ("summary", summary), ("contrasts", contrasts), ("limits", limits), ("groups", blocks)
    )}


def recount(folder):
    """Check published tables directly from trial records, with no PyTorch import."""
    import gzip
    from hashlib import sha256
    import json

    manifest = json.loads((folder/"manifest.json").read_bytes())
    with gzip.open(folder/"replay.jsonl.gz", "rb") as raw:
        stream = raw.read()
    if sha256(stream).hexdigest() != manifest["replay_uncompressed"]:
        raise ValueError("altered archive")
    data = [json.loads(line) for line in stream.splitlines()]
    tables = build(data)
    for name, content in tables.items():
        if (folder/name).read_bytes() != content:
            raise ValueError("altered table", name)
        if sha256(content).hexdigest() != manifest["outputs"][name]:
            raise ValueError("altered table hash", name)
    print("Recomputed", len(tables), "tables on", len(data), "paired designs")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[2]/"results/archival")
    recount(parser.parse_args().folder)
