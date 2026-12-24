"""Reconstruct response strings directly from emitted mechanisms and supports."""

from __future__ import annotations

import gzip
import json
import operator
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from . import PLAN, ROOT, require

CENSUS = {
    "five": ("strict", "census", 3338, 356352),
    "six": ("named", "namedsix", 150, 1520640),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Cohort:
    key: str
    path: Path
    count: int
    population: int
    spec: dict | None = None

    @property
    def budgets(self):
        return (3, 4) if self.spec else (3,)


def design():
    plans = ROOT / "experiments"
    require(digest(plans / "disclosure/PROTOCOL.md") == PLAN, "protocol")
    specs = (
        (
            "test.json",
            "datasets",
            "",
            "2bb950ee42da87f5eab06311f140e46b79c3bcbd1bab7c7eee52fdf6e9e6a671",
        ),
        (
            "incidence/cohorts.json",
            "incidence/data",
            "new-",
            "d40a9bd70f5ef2e26dbb3f11f7e2ae668ecf98885919d97ae51113366bf343f6",
        ),
    )
    for source, folder, prefix, pin in specs:
        require(digest(plans / source) == pin, source)
        for name, spec in json.loads((plans / source).read_bytes()).items():
            if spec["kind"] != "ordinary":
                file = ROOT / "results" / folder / f"{name}.jsonl.gz"
                yield Cohort(prefix + name, file, spec["count"], spec["count"], spec)
    for key, (source, _, count, total) in CENSUS.items():
        path = ROOT / "probefork/data" / f"{source}.tsv.gz"
        yield Cohort(key, path, count, total)


@dataclass(frozen=True)
class Menu:
    name: str
    arms: tuple[tuple[str, ...], tuple[str, ...]]
    weight: int = 1
    openings: tuple[tuple[int, ...], ...] | None = None

    @property
    def n(self):
        return len(self.arms[0])

    @property
    def m(self):
        return len(self.arms[0][0])

    def validate(self):
        """Check all hypotheses of the strength-two mask bound."""
        a, b = self.arms
        require(len(a) == len(b) > 0 and self.weight > 0, "mass", self.name)
        require(all(len(w) == self.m and set(w) <= {"0", "1"} for w in a + b), "word")
        left, right = Counter(a), Counter(b)
        sizes = [left[w] for w in a]
        require(sizes == [right[w] for w in b], "multiplicities")
        require(len(left) == len(right) == len(set(zip(a, b))), "different classes", self.name)
        different = [j for j, (x, y) in enumerate(zip(zip(*a), zip(*b))) if x != y]
        require(len(different) == 1, "change count", self.name)
        for j, k in combinations(range(self.m), 2):

            def counts(rows, j=j, k=k):
                return Counter((size, w[j], w[k]) for w, size in zip(rows, sizes))

            require(counts(a) == counts(b), "labeled two-test match", self.name, j, k)
        return max(sizes)


def light(device, fault, test):
    """Quarter-wave Fourier sum. Both components are small exact integers."""
    require(device["period"] == 4, "period")
    x, y = test["ref"]
    phase = (1, -1j, -1, 1j)
    z = complex(x, y)
    for u, v, amplitude in fault["sites"]:
        z += amplitude * phase[(u * test["u"] + v * test["v"]) % 4]
    return int(z.real * z.real + z.imag * z.imag > test["cut"])


OPS = {"and": operator.and_, "or": operator.or_, "xor": operator.xor}


def gate(device, fault, test):
    """One vector at a time. Evaluate each gate, then select the wire."""
    pins = [(test["vector"] >> i) & 1 for i in range(device["inputs"])]
    for op, a, b in device["gates"]:
        if fault["site"] == len(pins):
            if "stuck" in fault:
                pins.append(fault["stuck"])
                continue
            args = [a, b]
            args[fault["pin"]] = fault["source"]
            a, b = args
        pins.append(OPS[op](pins[a], pins[b]))
    return pins[test["wire"]]


def physical(line, i, cohort):
    spec = cohort.spec
    system = json.loads(line)
    source = cohort.key.removeprefix("new-")
    seed = spec["start"] + i
    # This aperture generation skipped exactly one prior-system collision.
    seed += int(cohort.key == "new-aperture" and seed >= 94000145)
    require(system["id"] == f"{source}-{i:05d}" and system["seed"] == seed, "system order")
    for field in ("n", "m", "kind", "budget", "domain", "mode"):
        require(spec[field] == system[field], "cohort", field)
    family = system["family"]
    unit = family["base"]
    require(unit["domain"] == system["domain"], "physics")
    tests = list(zip(unit["probes"], unit["invert"], strict=True))
    require(len(tests) == spec["m"] and len(unit["hypotheses"]) == spec["n"], "shape")
    tests += [family["arms"][s] for s in ("left", "right")]
    read = light if unit["domain"] == "optics" else gate
    rows = []
    for f in unit["hypotheses"]:
        raw = [read(unit["apparatus"], f, t) ^ invert for t, invert in tests]
        rows.append("".join(map(str, raw)))
    panels = []
    k = family["slot"]
    require(0 <= k <= spec["m"], "replacement index")
    for j, side in enumerate(("left", "right")):
        words = tuple(w[:k] + w[-2 + j] + w[k:-2] for w in rows)
        columns = [int("".join(bit[::-1]), 2) for bit in zip(*words)]
        require(columns == system["columns"][side], "physical measurements", system["id"], side)
        panels.append(words)
    return Menu(system["id"], tuple(panels))


def census(i, key, line, reference):
    values = tuple(map(int, line.split()))
    n, weight, x, y, *tail = reference.split()
    size = int(n)
    if key == "five":
        require(tuple(map(int, (n, weight, x, y))) == values, "five-test projection")
        # Names are ordered by the old four-bit word, then the fifth bit.
        order = sorted(range(32), key=lambda q: (q % 16, q // 16))
        arms = tuple(
            tuple(format(q, "05b")[::-1] for q in order if int(s) >> q & 1) for s in (x, y)
        )
    else:
        columns = tuple(map(int, tail.pop(0).split(",")))
        require((size, int(weight), *columns) == values[:-1], "six-test projection")
        joint = tuple("".join(str(c >> r & 1) for c in columns) for r in range(size))
        arms = tuple(tuple(w[:5] + w[j] for w in joint) for j in (5, 6))
    require(all(len(set(a)) == len(a) == size for a in arms), "nonunique census")
    require(
        [sum(1 << int(w[::-1], 2) for w in a) for a in arms] == [int(x), int(y)], "census support"
    )
    openings = tuple(tuple(map(int, q.split(","))) for q in tail)
    return Menu(f"{key}-{i}", arms, int(weight), openings)


def read(cohort):
    with gzip.open(cohort.path, "rt", encoding="utf8") as data:
        if cohort.key in CENSUS:
            file = ROOT / "results" / CENSUS[cohort.key][1] / "population.tsv"
            with file.open(encoding="utf8") as refs:
                next(refs)
                for i, (line, ref) in enumerate(zip(data, refs, strict=True)):
                    yield census(i, cohort.key, line, ref)
        else:
            for i, line in enumerate(data):
                yield physical(line, i, cohort)


def orbit_sizes(cohort):
    """Close supports under global signed permutations and arm reversal.

    Count each ordered pair once. Distinct five-test entries may belong
    to the same orbit, so compare their combined frequencies.
    """
    catalog = ROOT / "results" / CENSUS[cohort.key][1] / "population.tsv"
    records = defaultdict(int)
    for entry in catalog.read_text().splitlines()[1:]:
        _, w, a, b, *_ = entry.split()
        records[int(a), int(b)] += int(w)
    m = 5 if cohort.key == "five" else 6
    masks = [(i, sum(1 << v for v in range(1 << m) if v & (1 << i) == 0)) for i in range(m)]
    # Every simultaneous swap of adjacent ordinary coordinates and every
    # sign flip has a common 'low' and 'high' part for both supports.
    transforms = [(1 << i, mask) for i, mask in masks]
    for i in range(m - 2):
        low = sum(1 << v for v in range(1 << m) if (v >> i) & 3 == 1)
        transforms.append((1 << i, low))
    total = orbits = 0
    while records:
        pair = next(iter(records))
        active = [pair]
        visited = {pair}
        recorded = 0
        for a, b in active:
            recorded += records.pop((a, b), 0)
            neighbors = [(b, a)]
            for shift, low in transforms:
                xa = (a ^ (a >> shift)) & low
                xb = (b ^ (b >> shift)) & low
                neighbors.append((a ^ xa ^ (xa << shift), b ^ xb ^ (xb << shift)))
            for p in neighbors:
                if p not in visited:
                    visited.add(p)
                    active.append(p)
        require(recorded == len(visited), "orbit", pair, len(visited), recorded)
        orbits += 1
        total += recorded
    require(total == cohort.population, "orbit total")
    return orbits
