"""Replay the paired archives without disclosing their realized setting."""

from __future__ import annotations

import argparse
from functools import cache
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments.unknown.references import transfer
from probefork import Family, UnknownEpisode, UnknownOracle, Utility
from probefork.core import indices, prove, verify
from probefork.domains.recorded import records
from . import analyze

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/"results/recordings/data"
WEIGHTS = ROOT/"results/placement/fit"
OUT = ROOT/"results/archival"
PLAN = "3796bb00d96f7e18527be356e7667cdfa7ab12b2b55053b2389664fd0ceb0402"
WEIGHT_LIST = "b87376968d4c8bebbe2745a3e869eb5b75100130fbf0c115d84cb45d6c42bc1a"
PAIRS = {
    "airfoil": "57975d49e53d9033a015e80b73425c031b535ba8580bc189469c71ee095329f4",
    "iras": "1d147f2dd3257a3cad07954fc88329671eb5f741c36f1678c926f57fc2c7c4ff",
}
SEEDS = tuple(range(26001, 26025))
RULES = ("public", "assisted", "fixed", "entropy", "rollout", "replan")


def require(ok, *reason):
    if not ok:
        raise ValueError(*reason)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def weights():
    """Rebuild the untrained comparison, then read each circuit fit."""
    import torch
    from experiments.placement.model import actors

    torch.set_num_threads(1)
    models = {"hand": [3., 1., -2.]}
    hashes = {}
    for seed in SEEDS:
        initial = actors(seed, "initial")
        models[f"initial-{seed}"] = [*initial.weight[0].tolist(), initial.bias.item()]
        for method in ("plan", "sample"):
            name = f"{method}-{seed}"
            path = WEIGHTS/f"{name}.npz"
            hashes[path.name] = digest(path)
            with np.load(path, allow_pickle=False) as saved:
                require(len(saved.files) == 2, "extra parameters")
                models[name] = [*saved["weight"][0].tolist(), saved["bias"].item()]
    lines = "\n".join(f"{hashes[k]} {k}" for k in sorted(hashes))
    require(sha256(lines.encode()).hexdigest() == WEIGHT_LIST, "weight drift")
    return models


def rebuild(row):
    """Check every public prediction and the link from each name to its source record."""
    fam = Family.from_dict(row["family"])
    fam.check()
    source = records(row["domain"])
    hs = fam.base.as_dict()["hypotheses"]
    for i, h in zip(row["archive_indices"], hs, strict=True):
        require((tuple(h["source"]), tuple(h["values"])) == source[i], "changed measurement")
    tables = tuple(panel.compile() for panel in (fam.left, fam.right))
    for tab, key in zip(tables, ("left", "right"), strict=True):
        require((tab.n, tab.m) == (16, 7) and tab.columns == tuple(row["columns"][key]),
                "different compiled arm")
    return tables


def minimum_proofs(oracle):
    """For each world, smallest batch whose readings suffice. Eight means never."""
    tab = oracle.table
    lengths = [8]*tab.n
    for size in range(tab.m+1):
        for batch in combinations(range(tab.m), size):
            cells = [tab.full]
            for j in batch:
                col = tab.columns[j]
                cells = [p for s in cells for p in (s & col, s & ~col) if p]
            for s in cells:
                if oracle.now(s):
                    for w in indices(s):
                        lengths[w] = min(lengths[w], size)
    require(lengths.count(8) == tab.n-sum(map(oracle.now, tab.blocks)), "full menu")
    return lengths


def reference(public, expert, priority, budget):
    """Choose by the announced rule using only surviving public worlds."""
    tab = public.table

    def split(s, j):
        positive = s & tab.columns[j]
        return s ^ positive, positive

    def legal(s):
        return tuple(j for j in priority if 0 < s & tab.columns[j] < s)

    def entropy(s):
        return max(legal(s), key=lambda j: min(a.bit_count() for a in split(s, j)))

    @cache
    def complete(s, h):
        if not h or not legal(s):
            return public.now(s)
        return sum(complete(x, h-1) for x in split(s, entropy(s)))

    @cache
    def fixed(s, h):
        actions = legal(s)

        def score(batch):
            partition = [s]
            for j in batch:
                partition = [y for x in partition for y in split(x, j) if y]
            return sum(map(public.now, partition))

        tests = max(combinations(actions, min(len(actions), h)), key=score)
        return score(tests), tests

    best = fixed(tab.full, budget)[1]

    def choose(rule, h, s):
        valid = legal(s)
        if not valid:
            return None
        if rule == "entropy":
            return entropy(s)
        if rule == "rollout":
            return max(valid, key=lambda j: sum(complete(t, h-1) for t in split(s, j)))
        if rule == "fixed":
            return next((j for j in best if j in valid), None)
        if rule == "replan":
            if h == budget:
                return max(valid, key=lambda j: sum(fixed(t, h-1)[0] for t in split(s, j)))
            return fixed(s, h)[1][0]
        oracle = {"public": public, "assisted": expert}[rule]
        value = oracle.value(h, s)
        if value.neg_cost:
            forced = oracle.q(h, s)
            return next(j for j in valid if forced[j] == value)
        return None

    return choose


def deploy(tab, choose, budget):
    """Decisions are stored in heap order with the zero child first."""
    heap = [-1]*((1 << budget)-1)

    def visit(node, s, h):
        if h:
            j = choose(h, s)
            if j is not None:
                heap[node] = j
                yes = s & tab.columns[j]
                require(0 < yes < s, "uninformative purchase")
                visit(2*node+1, s ^ yes, h-1)
                visit(2*node+2, yes, h-1)

    visit(0, tab.full, budget)
    return tuple(heap)


def evidence(tab, tree, budget):
    """Every leaf must support an accepted report before it can score."""
    live, spent = [0]*32, [-1]*32
    assisted = public = 0

    def visit(node, path):
        nonlocal assisted, public
        if node < len(tree) and tree[node] >= 0:
            for bit in range(2):
                visit(node*2+1+bit, path+((tree[node], bit),))
            return
        answer = prove(tab, path)
        require(verify(tab, path, answer, budget=budget), "invalid evidence")
        mask = sum(1 << i for i in answer.candidates)
        if len({i % 16 for i in answer.candidates}) == 1:
            public |= mask
        for side in (mask & 65535, mask & ~65535):
            if side.bit_count() == 1:
                assisted |= side
        for i in answer.candidates:
            require(spent[i] == -1, "duplicate world")
            live[i], spent[i] = mask, len(path)

    visit(0, ())
    require(min(spent) >= 0 and public & ~assisted == 0, "incomplete partition")
    return dict(tree=tree, live=live, spent=spent, public=public, assisted=assisted)


def evaluate(tables, priority, budget, models):
    root = UnknownEpisode(tables, 0, 0, budget, target="specimen").observe()
    public = UnknownOracle.from_observation(root)
    expert = UnknownOracle(tables, target="assisted")
    policy = reference(public, expert, priority, budget)
    lookup, records = {}, []

    @cache
    def retain(tree):
        records.append(evidence(root.table, tree, budget))
        return len(records)-1

    for name in RULES:
        lookup[name] = retain(deploy(root.table, lambda h, s: policy(name, h, s), budget))
    for name, utility in models.items():
        actor = utility.planner(root, priority=priority)
        lookup[name] = retain(deploy(root.table, actor.choose, budget))
        actor._value.cache_clear()

    limits = vars(transfer(expert, budget)).copy()
    for name, solver in (("public", public), ("assisted", expert)):
        goal = solver.value(budget)
        selection = records[lookup[name]]
        require(goal.solved == selection[name].bit_count()
                and -goal.neg_cost == sum(selection["spent"]), "optimal path")
        require(name == "public" or
                (limits[name], limits[name+"_cost"]) == (goal.solved, -goal.neg_cost),
                "assisted range")
        limits[name] = goal.solved
        limits[name+"_cost"] = -goal.neg_cost
        limits[name+"_openings"] = [(x.solved, -x.neg_cost) for x in solver.q(budget)]
        require(all(x[name].bit_count() <= goal.solved for x in records), "over optimum")
    require(limits["low"] <= limits["cheap_low"] <=
            records[lookup["assisted"]]["public"].bit_count() <= limits["cheap_high"]
            <= limits["high"] <= limits["public"], "transfer bounds")
    return dict(limits=limits, lookup=lookup, traces=records)


def collect(models):
    rng = np.random.default_rng(261201)
    for domain, expected in PAIRS.items():
        path = DATA/f"{domain}-paired.jsonl.gz"
        require(digest(path) == expected, "catalog drift")
        with gzip.open(path, "rt", encoding="utf8") as f:
            items = [json.loads(line) for line in f]
        groups = {}
        for j, row in enumerate(items):
            require(domain == row["domain"] and row["kind"] == "paired", "source")
            block = tuple(row["archive_indices"])
            require(groups.setdefault(row["group"], block) == block, "changed group")
            priority = tuple(map(int, rng.permutation(7)))
            tables = rebuild(row)
            base = {k: row[k] for k in ("id", "group", "domain", "design")}
            proofs = minimum_proofs(UnknownOracle(tables, target="specimen"))
            result = {str(h): evaluate(tables, priority, h, models) for h in (3, 4)}
            yield dict(**base, priority=priority, minimum=proofs, runs=result)
            if (j+1) % 10 == 0 or j+1 == len(items):
                print(domain, j+1, "/", len(items), flush=True)
        names = [i for group in groups.values() for i in group]
        require(len(set(names)) == len(names), "overlap between groups")


def seal(path, data, check):
    if not check and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    require(path.read_bytes() == data, "replay mismatch", path)


def run(folder, check):
    require(digest(HERE/"PROTOCOL.md") == PLAN, "protocol drift")
    models = weights()
    rows = list(collect({k: Utility(*v) for k, v in models.items()}))
    products = analyze.build(rows)
    products["weights.json"] = encode(models)
    stream = b"".join(encode(row) for row in rows)
    archive = folder/"replay.jsonl.gz"
    if not check and not archive.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with archive.open("xb") as output, gzip.GzipFile(fileobj=output, mode="wb",
                                                        filename="", mtime=0) as gz:
            gz.write(stream)
    with gzip.open(archive, "rb") as f:
        require(f.read() == stream, "history drift")
    for name, data in products.items():
        seal(folder/name, data, check)
    raw = ROOT/"probefork/data/recordings"
    info = dict(protocol=PLAN, catalogs=PAIRS, fits=WEIGHT_LIST,
                recordings={name: digest(raw/name) for name in ("airfoil.dat", "iras.csv")},
                replay_uncompressed=sha256(stream).hexdigest(),
                outputs={name: sha256(data).hexdigest() for name, data in products.items()})
    seal(folder/"manifest.json", encode(info), check)
    print(len(rows), "paired instruments verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.check)
