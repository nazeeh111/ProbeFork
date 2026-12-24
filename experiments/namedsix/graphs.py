"""Construct public survivor graphs and deduplicate the original 34 features."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from struct import pack

import numpy as np

from experiments.merge import write_npz
from probefork import Oracle, Selector, Table
from probefork.realize import seed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
POPULATION = RESULTS / "namedsix/population.tsv"
PROTOCOL = "f64172ff9c0565f3c652c52749ee1b5e880904f583cca2a7c51d0b268cd676a5"
SIZES = {"six": (26, 28, 30, 32, 34), "seven": (38,)}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def plan():
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL, "changed protocol")
    require(
        digest(POPULATION) == "70cbd7ad77b80924a95cc5dfca8415ed1e6872525bf98628b93e211a0a45b4c0",
        "changed named six-test population",
    )
    return PROTOCOL


@dataclass(frozen=True)
class Record:
    weight: int
    arms: tuple[Table, Table]
    q: tuple[tuple[int, ...], tuple[int, ...]]

    def check(self):
        a, b = self.arms
        require(
            a.n == b.n and a.columns[:-1] == b.columns[:-1] and a.columns[-1] != b.columns[-1],
            "wrong intervention",
        )
        require(len(a.blocks) == len(b.blocks) == a.n, "incomplete words")
        qa, qb = self.q
        require(max(x + y for x, y in zip(qa, qb, strict=True)) < max(qa) + max(qb), "shared start")
        require((max(qa) == max(qb)) == (a.m == 6), "wrong relationship between optimum counts")
        for t, expected in zip(self.arms, self.q, strict=True):
            require(tuple(v.solved for v in Oracle(t).q(3)) == expected, "forced scores")
        for mask in range(1 << a.m):
            groups = []
            for t in self.arms:
                projected = [
                    sum((v << j) for j, v in enumerate(w) if mask >> j & 1) for w in t.rows()
                ]
                counts = Counter(projected)
                groups.append((counts, [counts[i] == 1 for i in projected]))
            (u, names), (v, other) = groups
            require(mask.bit_count() > 2 or u == v, "different low-order laws")
            require(
                sorted(u.values()) == sorted(v.values()) and names == other, "different fixed data"
            )


def population(section):
    if section == "seven":
        arms = seed("different-starts")
        panel = Record(1, arms, ((2, 2, 2, 2, 3, 2, 2), (2, 2, 2, 2, 3, 2, 4)))
        panel.check()
        return {38: [panel]}
    require(section == "six", "unknown analysis")
    rows = POPULATION.read_text().splitlines()
    require(rows[0].split("\t") == ["n", "weight", "x", "y", "columns", "qa", "qb"], "header")
    groups = defaultdict(list)
    seen = set()
    for line in rows[1:]:
        values = line.split("\t")
        n, w, x, y = map(int, values[:4])
        cols, qa, qb = (tuple(map(int, z.split(","))) for z in values[4:])
        require(len(cols) == 7 and w > 0 and 15360 % w == 0 and (x, y) not in seen, "invalid row")
        seen.add((x, y))
        arms = tuple(Table(n, (*cols[:5], c)) for c in cols[5:])
        for t, z in zip(arms, (x, y), strict=True):
            require(
                sum(1 << sum(v << j for j, v in enumerate(row)) for row in t.rows()) == z, "support"
            )
        r = Record(w, arms, (qa, qb))
        r.check()
        groups[n].append(r)
    require(tuple(sorted(groups)) == SIZES[section], "missing sizes")
    return dict(groups)


class FeatureBank:
    """Use the same deterministic byte order as experiments.census.unique."""

    def __init__(self):
        self.codes = {}

    def encode(self, features):
        key = pack("<34f", *features)
        return self.codes.setdefault(key, len(self.codes))

    def finish(self):
        keys = sorted(self.codes)
        inverse = np.zeros(len(keys), np.int32)
        for i, key in enumerate(keys):
            inverse[self.codes[key]] = i
        return np.frombuffer(b"".join(keys), "<f4").reshape(-1, 34), inverse


def graph(records, bank):
    tables = [t for r in records for t in r.arms]
    scorers = [Selector(t) for t in tables]
    n, m = tables[0].n, tables[0].m
    agenda = []
    known = {}

    def node(i, bits, h):
        key = i, bits, h
        if key not in known:
            known[key] = len(agenda)
            agenda.append(key)
        return known[key]

    for i, t in enumerate(tables):
        require(t.n == n and t.m == m and len(t.blocks) == n, "incompatible tables")
        node(i, t.full, 3)
    nodes, features, final = [], [], []
    # Breadth first. Only survivors and remaining horizon matter when
    # tests can be used once and repeating a constant test has no value.
    for i, live, h in agenda:
        mass = live.bit_count()
        row = [int(mass == 1) if h == 0 or mass == 1 else -1] + [0] * (3 * m)
        inputs = np.full((2, m), -1, np.int32)
        last = [0] * m
        if row[0] == -1:
            t = tables[i]
            for j in t.splitters(live):
                yes = live & t.columns[j]
                no = live ^ yes
                c = min(no.bit_count(), yes.bit_count())
                offset = 1 + 3 * j
                row[offset : offset + 3] = [c, node(i, no, h - 1), node(i, yes, h - 1)]
                if h == 1:
                    last[j] = int(yes.bit_count() == 1) + int(no.bit_count() == 1)
                x = scorers[i].features(live, h, j)
                limited = (*x[:20], *(0.0,) * 12, *x[32:])
                inputs[:, j] = [bank.encode(x), bank.encode(limited)]
        nodes.append(row)
        features.append(inputs)
        final.append(last)
    owner, live, h = zip(*agenda, strict=True)
    return dict(
        owner=np.asarray(owner, np.int32),
        live=np.asarray(live, np.uint64),
        h=np.asarray(h, np.int8),
        nodes=np.asarray(nodes, np.int32),
        last=np.asarray(final, np.int16),
        features=np.stack(features, axis=1),
        weights=np.array([r.weight for r in records], np.int64),
        columns=np.array([t.columns for t in tables], np.uint64),
        q=np.array([q for r in records for q in r.q], np.int16),
        fixed=np.array([Oracle(t).fixed(3)[0] for t in tables], np.int16),
        optimum_cost=np.array([-Oracle(t).value(3).neg_cost for t in tables], np.int16),
    )


def parity():
    """Compare valid public actions on every affordable state of three smaller devices."""
    from experiments import native

    total = 0
    for name in ("information", "same-rows", "pooled"):
        for t in seed(name):
            policy = Selector(t)
            for h in (3, 2, 1):
                groups = set()
                for js in combinations(range(t.m), 3 - h):
                    groups.update(Table(t.n, tuple(t.columns[j] for j in js)).blocks)
                live = sorted(s for s in groups if s.bit_count() > 1)
                cols = np.tile(t.columns, (len(live), 1))
                x, mask = native.inputs(t.n, cols, h, np.array(live))
                for s, feats, active in zip(live, x, mask, strict=True):
                    require(tuple(np.flatnonzero(active)) == t.splitters(s), "feature mask")
                    for j in t.splitters(s):
                        key = pack("<34f", *policy.features(s, h, j))
                        require(
                            key == feats[j].astype("<f4").tobytes(), "native feature discrepancy"
                        )
                        total += 1
    return total


def assemble(section):
    cases = population(section)
    bank = FeatureBank()
    graphs = {}
    for n in SIZES[section]:
        g = graphs[n] = graph(cases[n], bank)
        print(section, n, len(cases[n]), "pairs", len(g["nodes"]), "states", flush=True)
    x, index = bank.finish()
    for g in graphs.values():
        keys = g["features"]
        valid = keys >= 0
        keys[valid] = index[keys[valid]]
        require(np.all(valid[:, : len(g["q"])]), "noninformative opening")
        require(
            np.array_equal(keys[1, : len(g["q"]) : 2], keys[1, 1 : len(g["q"]) : 2]),
            "restricted roots",
        )
    return x, graphs


def run(dest):
    plan()
    metadata = {
        "protocol": PROTOCOL,
        "population": digest(POPULATION),
        "reference_actions": parity(),
    }
    for section in SIZES:
        x, graphs = assemble(section)
        write_npz(dest / section / "bank.npz", bank=x)
        for n, g in graphs.items():
            write_npz(dest / section / f"rows{n}.npz", **g)
        metadata[section] = {
            "features": len(x),
            "states": sum(len(t["nodes"]) for t in graphs.values()),
            "pairs": sum(int(t["weights"].sum()) for t in graphs.values()),
        }
    path = dest / "graphs.json"
    text = json.dumps(metadata, indent=2) + "\n"
    if not path.exists():
        with path.open("x") as f:
            f.write(text)
    require(path.read_text() == text, "different graph receipt")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    run(p.parse_args().dest)
