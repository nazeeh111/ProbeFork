"""Exploratory crossed intervals for Specimen against unrestricted re-planning.

Recompute outcomes by grouping worlds at deployed leaves. Draw the Cartesian
products of seed and whole-instrument indices without using the study reducer.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1]/"results/unknown/data"


def evaluate(columns, trees):
    systems = len(columns)
    values = (columns[..., None] >> np.arange(16)) & 1
    bits = values.transpose(0, 1, 3, 2).reshape(systems, 32, 7)
    nodes = np.zeros((len(trees), systems, 32), np.int16)
    active, charges = np.ones_like(nodes, bool), np.zeros_like(nodes)
    for _ in range(3):
        action = np.take_along_axis(trees, nodes, axis=2)
        active &= action >= 0
        reading = bits[np.arange(systems)[None, :, None], np.arange(32), action.clip(min=0)]
        nodes = np.where(active, 2*nodes+1+reading, nodes)
        charges += active
    same_name = np.ones_like(nodes, bool)
    for i in range(32):
        same_name &= (nodes != nodes[:, :, i:i+1]) | (np.arange(32) % 16 == i % 16)
    return same_name, charges


def check():
    rng = np.random.default_rng(250152)
    result = {}
    for key in ("aperture", "phase", "homometry", "rewire", "adder"):
        source = RAW/(key+".jsonl.gz")
        with gzip.open(source, "rt") as stream:
            rows = list(map(json.loads, stream))
        columns = np.array([[r["columns"][s] for s in ("left", "right")] for r in rows])
        path = HERE/"records"/(key+".npz")
        with np.load(path, allow_pickle=False) as f:
            labels = f["roster"].tolist()
            subset = [labels.index(f"specimen-{s}") for s in range(25101, 25125)]
            subset.append(labels.index("replan"))
            success, cost = evaluate(columns, f["moves"][0, subset])
            if not (np.array_equal(success, f["specimen"][0, subset])
                    and np.array_equal(cost, f["spent"][0, subset])):
                raise ValueError("outcome or expenditure mismatch", key)
        n = len(rows)
        diff = success[:-1].mean(-1)-success[-1].mean(-1)
        u = rng.integers(0, 24, (20000, 24), dtype=np.int64)
        v = rng.integers(0, n, (20000, n), dtype=np.int64)
        draws = np.empty(len(u))
        for i in range(0, len(u), 400):
            take = slice(i, i+400)
            draws[take] = diff[u[take, :, None], v[take, None, :]].mean((1, 2))
        result[key] = dict(systems=n, specimen=int(success[:-1].sum()),
                           specimen_cost=int(cost[:-1].sum()), replan=int(success[-1].sum()),
                           replan_cost=int(cost[-1].sum()), difference=float(diff.mean()),
                           interval=np.quantile(draws, [.025, .975], method="linear").tolist(),
                           records=hashlib.sha256(path.read_bytes()).hexdigest(),
                           raw=hashlib.sha256(source.read_bytes()).hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    fresh = check()
    if args.print:
        print(json.dumps(fresh, indent=2, sort_keys=True))
    elif fresh != json.loads((HERE/"unrestricted.json").read_bytes()):
        raise ValueError("changed exploratory contrast")
    else:
        print("Five paired comparisons matched.")
