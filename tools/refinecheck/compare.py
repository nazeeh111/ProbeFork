"""Compare the independently sealed receipts against the public study files."""

from __future__ import annotations

import csv
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from .copies import BASE, COPIES, replay
from .search import HERE, ROOT, checksum, digest, require

OUT = ROOT/"results/refinement"


def sheet(path, keys):
    rows = {}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["policy"]+("-"+row["seed"] if row.get("seed") else "")
            key = (*(int(row[k]) for k in keys), name)
            require(key not in rows, "duplicate record", path, key)
            rows[key] = row
    return rows


def close(actual, expected, tolerance=0.):
    if isinstance(expected, bool):
        return str(expected) == actual
    if expected is None:
        return not actual
    return abs(float(actual)-float(expected)) <= tolerance


def compare_depth(folder=OUT):
    prior = json.loads((HERE/"depth.json").read_bytes())
    labels = prior["labels"]
    rows = sheet(folder/"depth.csv", ("order", "depth"))
    count = total = 0
    error = 0.
    for key, example in prior["examples"].items():
        k = int(key)
        a, b = (example[z] for z in "AB")
        n = a["names"]
        states = [x+y for x, y in zip(a["states"], b["states"], strict=True)]
        with np.load(folder/f"depth-{k}.npz", allow_pickle=False) as raw:
            roster = raw["roster"].tolist()
            require(np.array_equal(states, raw["nodes"]), "node count", k)
            require(sorted(roster) == sorted(labels), "actor inventory", k)
            permutation = [roster.index(s) for s in labels]
            seen = {"nodes", "roster"}
            for cap in sorted({2, k, k+1}):
                for stage in range(k+1):
                    name = f"depth_{cap}_step_{stage}"
                    seen.add(name)
                    sets = raw[name][:, permutation]
                    index = f"d{stage}h{min(cap, k+1-stage)}"
                    edges = np.split(sets, [a["states"][stage]])
                    for arm, mask in zip((a, b), edges, strict=True):
                        require(checksum(mask) == arm["masks"][index], "action set", k, name)
                        total += mask.size
                for i, label in enumerate(labels):
                    x, y = a["outcomes"][str(cap)][i], b["outcomes"][str(cap)][i]
                    expected = dict(budget=k+1, names=n, worlds=4*n, states=sum(states),
                                    shared=4 << k, optimum=6 << k,
                                    mask_a=a["roots"][cap-1][i], mask_b=b["roots"][cap-1][i],
                                    sign_pass=prior["signs"][i], a=Fraction(x[0]), b=Fraction(y[0]),
                                    wins=Fraction(x[0])+Fraction(y[0]),
                                    continuation=Fraction(x[6])+Fraction(y[6]),
                                    purchases=Fraction(x[1])+Fraction(y[1]),
                                    low=x[2]+y[2], high=x[3]+y[3])
                    row = rows.pop((k, cap, label))
                    for field, value in expected.items():
                        require(close(row[field], value, 1e-10), "depth", k, cap, label, field)
                        if isinstance(value, Fraction):
                            error = max(error, abs(float(value)-float(row[field])))
                    count += 1
            require(set(raw.files) == seen and len(raw.files) == len(seen),
                    "unexpected depth fields", k)
    require(not rows, "extra rows")
    return dict(depth_rows=count, action_masks=total, worst_float_error=error)


def compare_copies(path=BASE, folder=OUT):
    prior = json.loads((HERE/"copies.json").read_bytes())
    results = prior["results"]
    labels = prior["labels"]
    checks = json.loads((folder/"checks.json").read_bytes())
    require(checks["source"] == digest(path), "original deployment changed")
    require(checks["reference"] == {"shared": results["shared"], "optimum": results["separate"]},
            "opening ceilings")
    with np.load(path, allow_pickle=False) as src:
        names, columns = src["ids"], src["columns"]
    totals = sheet(folder/"copies.csv", ("copies",))
    seeds = sheet(folder/"copies-seeds.csv", ("copies",))
    summary = {(r["d"], r["group"]): r for r in results["aggregate"]}
    rechecked = {name: [] for name in ("actions", "spent", "live", "history", "specimen", "positive")}
    count = 0
    for d in COPIES:
        with np.load(folder/f"labels-{d}.npz", allow_pickle=False) as raw:
            roster = raw["roster"].tolist()
            require(sorted(roster) == sorted(labels) and np.array_equal(raw["ids"], names),
                    "data order", d)
            order = [roster.index(s) for s in labels]
            # Normalize the two storage conventions before comparing any fields.
            actual = {name: raw[name][:, order].swapaxes(0, 1)
                      for name in ("actions", "live", "spent", "positive")}
            history = []
            for i, (x, y) in enumerate(columns):
                record = replay(x | (y << 16), actual["actions"][:, i])
                for field in ("live", "spent"):
                    require(np.array_equal(record[field], actual[field][:, i]), "tree replay", d, i)
                history.append(record["history"])
            live = actual["live"]
            actual["history"] = np.stack(history, axis=1)
            actual["specimen"] = np.bitwise_count((live >> 16) | (live & 65535)) == 1
            for key in rechecked:
                rechecked[key].append(actual[key])

            def group(array):
                return array.reshape(len(labels), 320, -1).sum(2).T

            won, pred = actual["specimen"], actual["positive"]
            old = rechecked["specimen"][0]
            heads = actual["actions"][:, :, 0]
            metrics = dict(
                wins=group(won), purchases=group(actual["spent"]),
                gained=group(won & ~old), lost=group(old & ~won),
                false_positive=group(pred & ~won), false_negative=group(~pred & won),
                changed=group(actual["history"] != rechecked["history"][0]),
                switched=(heads[:, ::2] != heads[:, 1::2]).T.astype(int),
                first_changed=group(heads != rechecked["actions"][0][:, :, 0]),
            )
            for name, val in metrics.items():
                require(np.array_equal(raw[name][:, order], val), "different pair counts", d, name)
                count += val.size
            fields = set(metrics) | {"roster", "ids", "actions", "live", "spent", "positive"}
            require(len(raw.files) == len(fields) and set(raw.files) == fields, "extra fields")
        for j, label in enumerate(labels):
            r = seeds.pop((d, label))
            cert = results["per_actor"]["certificates"][COPIES.index(d)][j]
            require(close(r["certified"], bool(cert)) and int(r["trials"]) == 20480,
                    "certificate", d, label)
            for field, val in metrics.items():
                require(int(r[field]) == val[:, j].sum(), "seed totals", d, label, field)
        for method in ("plan", "sample", "hand"):
            r = totals.pop((d, method))
            frozen = summary[d, method]
            require(int(r["trials"]) == 20480*frozen["fits"] and
                    int(r["certified"]) == frozen["values"]["certificates"], "roster")
            for field in ("difference", "low", "high"):
                require(close(r[field], frozen[field], 1e-12), "inference", d, method, field)
            require(close(r["rate"], frozen["values"]["wins"]/int(r["trials"]), 1e-12), "rate")
            members = [j for j, label in enumerate(labels) if label.split("-")[0] == method]
            for field, val in metrics.items():
                require(int(r[field]) == val[:, members].sum(), "aggregate", d, method, field)
    for key, arrays in rechecked.items():
        require(checksum(np.stack(arrays)) == prior["arrays"][key], "different decisions", key)
    require(not totals and not seeds, "additional summary rows")
    return dict(copy_trials=int(np.size(rechecked["live"])), pair_counts=int(count),
                copy_rows=len(labels)*4, contrasts=8)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, default=BASE)
    args = parser.parse_args()
    print(compare_depth(), flush=True)
    print(compare_copies(args.deployment), flush=True)
