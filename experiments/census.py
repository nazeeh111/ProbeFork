"""Score the finite five-test population and calculate exact information ceilings.

The root bounds optimize over any decision function of the whole unordered
feature multiset. The empirical policies use one shared scalar scorer per test.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import ctypes as C
from fractions import Fraction
from itertools import permutations
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from probefork.realize import _decode
from tools.census import read, CASES, HOME
from . import native

PROGRAM = Path(__file__).with_suffix(".cpp")
LIB = HOME / "work/native/census.so"
MODES = ("smol", "smol_standard", "smol_ordinary", "smol_summary", "grid")
COUNT = {12: 5760, 14: 25344, 16: 161280, 18: 105216, 20: 58752}
N_PAIRS = sum(COUNT.values())
ORDER = np.array(list(permutations(range(5))), dtype=np.int8)


def compile_engine():
    LIB.parent.mkdir(parents=True, exist_ok=True)
    temp = LIB.with_suffix(f".{os.getpid()}.so")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-Wall", "-Wextra",
                    "-pedantic", "-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared",
                    str(PROGRAM), "-o", str(temp)], check=True)
    temp.replace(LIB)


def engine(nodes, ties, roots):
    """Evaluate both deployments over every priority. Children follow their parents."""
    if not LIB.is_file() or LIB.stat().st_mtime_ns < PROGRAM.stat().st_mtime_ns:
        raise RuntimeError("build the engine using python -m experiments.census build")
    fn = C.CDLL(str(LIB)).census
    fn.argtypes = [C.c_int] * 3 + [C.c_void_p] * 3
    fn.restype = C.c_int
    if (nodes.ndim != 2 or nodes.shape[1] != 16 or ties.ndim != 2 or
            ties.shape[1] != len(nodes) or ties.dtype != np.uint8 or nodes.dtype != np.int32 or
            not 0 < roots <= len(nodes) or max(roots * 480, len(nodes)) * len(ties) >= 2**31 or len(nodes) * 16 >= 2**31):
        raise ValueError("unsupported graph dimensions or types")
    nodes, ties = map(np.ascontiguousarray, (nodes, ties))
    out = np.empty((len(ties), roots, 120, 4), np.uint8)
    status = fn(len(nodes), roots, len(ties), nodes.ctypes.data, ties.ctypes.data, out.ctypes.data)
    if status:
        raise ValueError(f"invalid five-test evaluation ({status})")
    return out


def unique(x):
    """Map bit-identical full feature vectors to one code, preserving float32 values."""
    v = np.ascontiguousarray(x, dtype="<f4").reshape(-1, 34)
    keys, inverse = np.unique(v.view("V136"), return_inverse=True)
    return keys.view("<f4").reshape(-1, 34), inverse.reshape(x.shape[:-1]).astype(np.int32)


def build_graph(n, cases):
    """Compile public observations once. State index 2*i+a is the root of arm a of pair i."""
    from .lookahead import graph

    words = np.array([[x[2], x[3]] for x in cases], np.uint32)
    columns = np.array([_decode(5, int(s)).columns for s in words.flat], np.uint32)
    q = np.array([v for x in cases for v in x[4:]], np.int32)
    if not np.array_equal(columns[::2, :4], columns[1::2, :4]):
        raise ValueError("changed a base column")
    if not np.array_equal(native.oracle(n, columns, 3)[0][:, 1:], q):
        raise ValueError("reference disagreement")
    layers = graph(n, columns, 3)
    sizes = [len(x.live) for x in layers]
    nodes = np.zeros((sum(sizes), 16), np.int32)
    features = np.full((len(nodes), 5), -1, np.int32)
    last = np.zeros((len(nodes), 5), np.int16)
    pieces = []
    start = count = 0
    for i, layer in enumerate(layers):
        end = start + sizes[i]
        stage = nodes[start:end]
        if not layer.h:
            stage[:, 0] = (layer.mass == 1)
            break
        stage[:, 0] = np.where(layer.open, -1, 1)
        child = layers[i+1]
        nxt = layer.next
        stage[:, 1::3] = np.where(layer.mask, child.mass[nxt].min(2), 0)
        stage[:, 2::3] = nxt[:, :, 0] + end
        stage[:, 3::3] = nxt[:, :, 1] + end
        if layer.h == 1:
            last[start:end] = np.where(layer.mask, child.terminal[nxt].sum(2), 0)
        x, valid = native.inputs(n, columns[layer.owner], layer.h, layer.live)
        if not np.array_equal(valid, layer.mask):
            raise ValueError("incorrect available actions")
        block, codes = unique(x[valid])
        features[start:end][valid] = codes + count
        count += len(block)
        pieces.append(block)
        start = end
    bank, inverse = unique(np.concatenate(pieces))
    valid = features >= 0
    features[valid] = inverse[features[valid]]
    if not valid[:len(q)].all():
        raise ValueError("degenerate first test")
    return dict(support=words, q=q, weights=np.array([c[1] for c in cases], np.int32),
                nodes=nodes, last=last, features=features), bank


def graphs(cases):
    groups = defaultdict(list)
    for row in cases:
        groups[row[0]].append(row)
    result = {}
    banks = []
    size = 0
    for n in sorted(groups):
        data, bank = build_graph(n, groups[n])
        idx = data["features"]
        idx[idx >= 0] += size
        size += len(bank)
        banks.append(bank)
        result[n] = data
        print(n, "rows", len(groups[n]), "records", len(data["nodes"]), "states", flush=True)
    full = np.concatenate(banks)
    restricted = full.copy()
    restricted[:, 20:32] = 0
    bank, maps = unique(np.stack((full, restricted)))
    for data in result.values():
        ix = data["features"]
        data["features"] = np.where(ix[None] >= 0, maps[:, ix], -1)
    return result, bank

def score(bank, root, seeds):
    """Cache one logit per observed vector in deterministic batches."""
    import torch
    from .evaluate import load_agents

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    agents = [a for a in load_agents(root / "weights", list(MODES), seeds)
              if not a[0].startswith("init:")]
    with torch.no_grad():
        raw = torch.from_numpy(bank.copy())[:, None, :]
        ones = torch.ones((len(bank), 1), dtype=torch.bool)
        output = np.stack([torch.cat([agent(raw[s:s+2048], ones[s:s+2048])[:, 0]
                         for s in range(0, len(raw), 2048)]).numpy()
                          for _, agent, mode in agents])
    if not np.isfinite(output).all():
        raise ValueError("nonfinite logits")
    return dict(bank=bank, logits=output, names=np.array([a[0] for a in agents]))


def top(values, valid):
    x = np.where(valid, values, -np.inf)
    best = (x == x.max(axis=-1, keepdims=True)) & valid
    return (best.astype(np.uint8) @ np.array([1, 2, 4, 8, 16], np.uint8))


def base_masks(data, scores):
    """The engine receives only a set of maximizing actions at each state."""
    full, limited = data["features"]
    bias = data["nodes"][:, 1::3]
    valid = bias > 0
    if not np.array_equal(valid, full >= 0) or not np.array_equal(valid, limited >= 0):
        raise ValueError("wrong feature map")
    candidates = [top(bias, valid), top(32*data["last"]+bias, valid)]
    for label, logit in zip(scores["names"], scores["logits"], strict=True):
        features = limited if label.startswith("smol_summary:") else full
        candidates.append(top(logit[features], valid))
    return np.stack(candidates)


def deployments(data, scores):
    ties = base_masks(data, scores)
    events = engine(data["nodes"], ties, len(data["q"]))
    return dict(**data, ties=ties, events=events, names=np.array(["entropy", "last", *scores["names"]]))


def information(all_data):
    """Optimize the first choice given the entire unordered feature multiset.

    For each information set and action type, accumulate the weighted mean
    impact of a uniform choice among identical copies. An arbitrary policy
    can attain the larger of these sums by a lookup. No randomization helps.
    """
    out = []
    for scope, members in [("all", all_data), *((str(n), {n: d}) for n, d in all_data.items())]:
        total = 0
        unlimited = common = random = Fraction()
        sets = [defaultdict(Counter), defaultdict(Counter)]
        identical = [0, 0]
        for n, data in members.items():
            for i, w in enumerate(data["weights"].tolist()):
                x, y = data["q"][2*i:2*i+2].tolist()
                total += w
                unlimited += Fraction(w*(max(x)+max(y)), 2*n)
                common += Fraction(w*max(a+b for a, b in zip(x, y, strict=True)), 2*n)
                random += Fraction(w*(sum(x)+sum(y)), 10*n)
                for k, keys in enumerate(sets):
                    vectors = data["features"][k, 2*i:2*i+2].tolist()
                    if vectors[0] == vectors[1]:
                        identical[k] += w
                    for f, values in zip(vectors, (x, y), strict=True):
                        key = tuple(sorted(f))
                        for a, v in zip(f, values, strict=True):
                            keys[key][a] += Fraction(w*v, 2*n*f.count(a))
        optimum, shared, baseline = (v / total for v in (unlimited, common, random))
        values = [sum(max(h.values()) for h in keys.values()) / total for keys in sets]
        if not baseline <= values[1] <= min(shared, values[0]) or values[0] > optimum:
            raise ValueError("contradictory information bounds")
        if identical[1] != total:
            raise ValueError("restricted features distinguish a matched pair")
        record = dict(rows=scope, ordered_pairs=total, full_groups=len(sets[0]),
                      restricted_groups=len(sets[1]), full_same=identical[0],
                      restricted_same=identical[1])
        for key, v in zip(("random", "restricted", "full", "shared", "oracle"),
                           (baseline, values[1], values[0], shared, optimum), strict=True):
            record[key] = float(v)
            record[key + "_fraction"] = str(v)
        out.append(record)
    return out

def summaries(all_data):
    """Each finite-action selector and priority combination has integer counts."""
    limits = information(all_data)
    detail, means = [], []
    scopes = [all_data, *({n: data} for n, data in all_data.items())]
    for bound, members in zip(limits, scopes, strict=True):
        counts = defaultdict(Counter)
        scale = math.lcm(*members)
        for n, data in members.items():
            we = data["weights"].astype(np.int64)[:, None]
            q = data["q"]
            best = q.max(axis=1)[:, None]
            if not ((q[0::2]+q[1::2]).max(1) < (best[0::2]+best[1::2])[:, 0]).all():
                raise ValueError("shared optimal root")
            if not (data["events"][:, :, :, 3] >= data["events"][:, :, :, 1]).all():
                raise ValueError("rollout reduced expected reward")
            for base, x in zip(data["names"], data["events"], strict=True):
                for start, name in ((0, str(base)), (2, "step_" + str(base))):
                    actions = x[:, :, start]
                    hits = x[:, :, start+1]
                    forced = np.take_along_axis(q, actions, axis=1)
                    if np.any(hits > forced):
                        raise ValueError("deployed policy beat its forced-opening optimum")
                    both = (forced == best).reshape(-1, 2, 120).all(1)
                    changed = actions[::2] != actions[1::2]
                    if name.startswith("smol_summary:") and changed.any():
                        raise ValueError("a restricted selector distinguished a pair")
                    def value(arr):
                        return (scale//n)*int((arr.reshape(-1, 2, 120).sum(1)*we).sum())

                    counts[name].update(won=value(hits), chosen=value(forced),
                                        switched=int((changed*we).sum()), both=int((both*we).sum()))
        den = 120 * bound["ordered_pairs"]
        grouped = defaultdict(list)
        for name, c in counts.items():
            opening = Fraction(c["chosen"], 2*scale*den)
            success = Fraction(c["won"], 2*scale*den)
            shared = Fraction(bound["shared_fraction"])
            if not name.startswith("step_"):
                restricted = name.startswith(("smol_summary:", "entropy", "last"))
                limit = bound["restricted_fraction" if restricted else "full_fraction"]
                if opening > Fraction(limit):
                    raise ValueError(f"{name} above information bound")
            metrics = dict(opening=float(opening), success=float(success), margin=float(opening-shared),
                           realized=float(success-shared), switch=c["switched"]/den, both=c["both"]/den)
            method, _, seed = name.partition(":")
            detail.append(dict(rows=bound["rows"], policy=method, seed=seed, **metrics,
                               opening_fraction=str(opening), success_fraction=str(success)))
            grouped[method].append(metrics)
        for label, group in grouped.items():
            values = {k: math.fsum(g[k] for g in group)/len(group) for k in group[0]}
            means.append(dict(rows=bound["rows"], policy=label, runs=len(group), **values))
    return {"information": limits, "per_seed": detail, "policies": means}


def write_table(rows, file):
    from io import StringIO

    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = text.getvalue().encode()
    if file.exists():
        if file.read_bytes() != content:
            raise ValueError(f"incompatible table {file}")
    else:
        file.write_bytes(content)


def run(population, root, folder, *, rescore=True):
    from .merge import write_npz, load

    cases = list(read(population))
    tally = Counter()
    for n, weight, *_ in cases:
        tally[n] += weight
    if tally != COUNT or cases != sorted(set(cases)):
        raise ValueError("unexpected case list")
    data, bank = graphs(cases)
    seeds = json.loads((PROGRAM.parent / "run.json").read_text())["seeds"]
    file = folder / "logits.npz"
    scores = score(bank, root, seeds) if rescore else load(file)
    expected = {m + ":" + str(s) for s in seeds for m in (*MODES, "smol_init")}
    if set(scores["names"]) != expected or len(scores["names"]) != len(expected):
        raise ValueError("wrong policies")
    if not np.array_equal(bank, scores["bank"]):
        raise ValueError("changed feature bank")
    write_npz(file, **scores)
    print(len(bank), "feature vectors", len(scores["names"]), "checkpoints or initializations",
          flush=True)
    for n in data:
        output = deployments(data[n], scores)
        write_npz(folder/f"rows{n}.npz", **output)
        data[n] = output
        print(n, "rows fully replayed", flush=True)
    for key, rows in summaries(data).items():
        write_table(rows, folder / (key+".csv"))
    print(N_PAIRS, "ordered pairs, each with 120 column orders and both arms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "evaluate", "replay"])
    parser.add_argument("--input", type=Path, default=CASES)
    parser.add_argument("--folder", type=Path, default=CASES.parent)
    parser.add_argument("--results", type=Path, default=HOME/"results")
    args = parser.parse_args()
    if args.stage == "build":
        native.build()
        compile_engine()
        return
    run(args.input, args.results, args.folder, rescore=args.stage == "evaluate")


if __name__ == "__main__":
    main()
