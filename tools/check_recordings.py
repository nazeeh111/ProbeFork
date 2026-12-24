"""Independent, standard-library audit of the published measurement experiment.

Run python -m tools.check_recordings results/recordings/data
and append --paths results/recordings/paths to check the full experiment.
This also audits group, policy and seed means in the neighboring tables/
directory if present. Use --tables DIR to require them at a specific path.
No generator, simulator, oracle or policy code is imported. See
probefork/data/recordings/CREDITS.md and experiments/RECORDINGS.md.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import json
import sys
from array import array
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, pairwise
from math import prod
from pathlib import Path
from random import Random
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "probefork" / "data" / "recordings"
HASHES = {
    "airfoil.dat": "10ee06e6cfb27dae6b44213d421d217012fb1f9b697592e73a4e4016b52d425f",
    "iras.csv": "76683f33f450be3f092ffcf14cb312e9bfb80ba38efccc7dfe9a300c16a704ae",
}
HZ = (800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300)
BANDS = [(band, i + 1) for band, n in (("blue", 44), ("red", 49)) for i in range(n)]
APPARATUS = {
    "airfoil": {"scale": 1000, "ordinary": 6, "channels": [f"{f} Hz" for f in HZ]},
    "iras": {"scale": 10**6, "ordinary": 44, "channels": [f"{s} {i}" for s, i in BANDS]},
}
ROWS = frozenset(range(16))
KINDS = ("absolute", "difference", "paired")
CLASSICAL = ("entropy", "classes", "ec2", "rollout", "oracle", "fixed")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "duplicate JSON key")
    return result


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line, object_pairs_hook=unique)


def read_sources(folder=SOURCES):
    """Parse every input row, including incomplete configurations and the final three spectra."""
    for name, digest in HASHES.items():
        check(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, f"source {name}")

    def scaled(text, scale):
        value = Fraction(text) * scale
        check(value.denominator == 1, "unrepresentable measurement")
        return value.numerator

    spectra = defaultdict(dict)
    with (folder / "airfoil.dat").open(encoding="ascii") as stream:
        for line in stream:
            f, angle, chord, speed, thickness, y = line.split()
            group = spectra[angle, chord, speed, thickness]
            check(int(f) not in group, "duplicate frequency")
            group[int(f)] = scaled(y, 1000)
    check(len(spectra) == 106 and sum(map(len, spectra.values())) == 1503, "airfoil coverage")
    airfoil = [
        {"source": list(labels), "values": [curve[f] for f in HZ]}
        for labels, curve in spectra.items()
        if set(HZ) <= curve.keys()
    ]
    check(len(airfoil) == 80, "ten-frequency coverage")
    iras = []
    with (folder / "iras.csv").open(newline="", encoding="ascii") as stream:
        reader = csv.DictReader(stream)
        names = [f"{band}-band-flux_{i}" for band, i in BANDS]
        check(reader.fieldnames[10:] == names, "IRAS channel order")
        for row in reader:
            values = [scaled(row[k], 10**6) for k in names]
            # The archive normalizes over both bands. This is an empirical rounding bound.
            check(abs(sum(values) - 93 * 5000 * 10**6) < 93 * 3000, "IRAS normalization")
            iras.append({"source": [row["LRS-name"]], "values": values})
    check(len(iras) == len({h["source"][0] for h in iras}) == 531, "IRAS source identities")
    check(len({tuple(h["values"]) for h in iras}) == 531, "duplicate IRAS spectrum")
    return {"airfoil": airfoil, "iras": iras}


def fingerprint(cols, n=16):
    """Rebuild each sorted Hamming-distance profile from the test outcomes."""
    words = [sum(((col >> i) & 1) << j for j, col in enumerate(cols)) for i in range(n)]
    distances = sorted(sorted((x ^ y).bit_count() for y in words) for x in words)
    return hashlib.sha256(encode([len(cols), distances])).hexdigest()


def exclusions():
    """Check split membership using the other studies' actual columns, including controls."""
    seen = set()
    folder = ROOT / "results" / "datasets"
    for study in ("train", "test", "replication"):
        spec = json.loads((ROOT / "experiments" / f"{study}.json").read_text())
        for name, cfg in spec.items():
            count = 0
            arms = {"random"} if cfg["kind"] == "ordinary" else {"base", "control", "left", "right"}
            for r in records(folder / f"{name}.jsonl.gz"):
                check(r["id"] == f"{name}-{count:05d}" and r["n"] == cfg["n"], f"split {name}")
                check(set(r["columns"]) == arms, f"missing split arm in {r['id']}")
                inv = {arm: fingerprint(col, cfg["n"]) for arm, col in r["columns"].items()}
                check(inv == r["invariants"], f"bad prior invariant in {r['id']}")
                seen.update(inv.values())
                count += 1
            check(count == cfg["count"], f"incomplete split {name}")
    return seen


def instruments(domain, library, kind):
    """Sweep each ordered signal from low to high, moving tied rows together.

    A key is a set of row indices on the smaller side, excluding the last row
    in an 8:8 tie. Retain the first physical realization of each split per band.
    """
    banks = [{}, {}]
    cut = APPARATUS[domain]["ordinary"]
    values = list(zip(*(h["values"] for h in library), strict=True))
    for j, channel in enumerate(values):
        start = cut if j >= cut else 0
        if kind == "absolute":
            refs = [None]
        elif domain == "airfoil":
            refs = range(start, j)
        else:
            refs = [] if j == start else [j - 1]
        for i in refs:
            levels = defaultdict(set)
            for r, reading in enumerate(channel):
                levels[reading if i is None else reading - values[i][r]].add(r)
            above = ROWS
            for lo, hi in pairwise(sorted(levels)):
                above = above - levels[lo]
                key = min((above, ROWS - above), key=lambda s: (len(s), 15 in s))
                probe = {"channel": j, "minus": i, "twice_cut": lo + hi}
                banks[int(j >= cut)].setdefault(key, (probe, int(above != key)))
    return banks


def blocks(cols):
    groups = defaultdict(set)
    for i in range(16):
        groups[tuple(i in c for c in cols)].add(i)
    return frozenset(map(frozenset, groups.values()))


def refine(old, test):
    return frozenset(part for group in old for part in (group & test, group - test) if part)


def stratified(cols, x, y, refined):
    def counts(test):
        return Counter(
            (len(group), j, i in col, i in test)
            for group in refined
            for i in group
            for j, col in enumerate(cols)
        )

    return counts(x) == counts(y)


def proposals(rng, ordinary, extra):
    """Reconstruct the seeded search using explicit sets and contingency tables."""
    by_count = defaultdict(list)
    for c in extra:
        if len(c) >= 2:
            by_count[len(c)].append(c)
    pairs = [
        (x, y)
        for bucket in by_count.values()
        for x, y in combinations(bucket, 2)
        if 4 <= len(x ^ y) <= 12
    ]
    rng.shuffle(pairs)
    for x, y in pairs[:256]:
        eligible = [c for c in ordinary if len(c & x) == len(c & y)]
        if len(eligible) < 6:
            continue
        full = blocks(eligible)
        if any(len(g & (x ^ y)) not in (0, len(g)) for g in full):
            continue
        if all(len(g & x) == len(g & y) for g in full):
            continue
        if all(g <= x or g.isdisjoint(x) for g in full):
            # Select two rows separated by both extras to preserve an ambiguity.
            options = [
                (i, j)
                for a, b in ((x & y, ROWS - x - y), (x - y, y - x))
                for i in sorted(a)
                for j in sorted(b)
            ]
            rng.shuffle(options)
            for i, j in options:
                possible = [c for c in eligible if (i in c) == (j in c)]
                if len(possible) >= 6:
                    eligible = possible
                    break
            else:
                continue
        for _ in range(3):
            cols = rng.sample(eligible, 6)
            old = blocks(cols)
            refined = refine(old, x)
            if refined == old or refined != refine(old, y):
                continue
            if any(all(len(g & x) == len(g & z) for g in old) for z in (y, ROWS - y)):
                continue
            if not stratified(cols, x, y, refined):
                continue
            controls = [c for c in by_count[len(x)] if c not in cols and refine(old, c) == old]
            if controls:
                yield cols, x, y, rng.choice(controls)


def draws(key, banks, paired):
    """The six published cohorts have four retained proposals and zero collisions per group."""
    rng = Random(key)
    ordinary, extra = banks
    for attempt in range(1, 129):
        if not paired:
            selected = rng.sample(list(ordinary), 6)
            last = rng.choice([c for c in extra if c not in selected])
            probes = [ordinary[c][0] for c in selected] + [extra[last][0]]
            rng.shuffle(probes)
            yield attempt, probes, [rng.randrange(2) for _ in probes], -1, {}
            continue
        for selected, x, y, control in proposals(rng, ordinary, extra):
            if rng.randrange(2):
                x, y = y, x
            probes = [ordinary[c][0] for c in selected]
            invert = [rng.randrange(2) for _ in selected]
            slot, flip = rng.randrange(7), rng.randrange(2)
            arms = {
                arm: [extra[c][0], extra[c][1] ^ flip]
                for arm, c in (("left", x), ("right", y), ("control", control))
            }
            yield attempt, probes, invert, slot, arms


def response(library, probe, invert):
    """Re-evaluate an archived measurement by strict comparison in half-integer units."""
    i, j = probe["channel"], probe["minus"]
    threshold = Fraction(probe["twice_cut"], 2)
    readings = [h["values"][i] - (0 if j is None else h["values"][j]) for h in library]
    lo = max(v for v in readings if v <= threshold)
    hi = min(v for v in readings if v > threshold)
    check(Fraction(lo + hi, 2) == threshold, "cut is not the consecutive-level midpoint")
    return frozenset(i for i, v in enumerate(readings) if (v > threshold) != invert)


def mask(rows):
    return sum(1 << i for i in rows)


def verify_menu(record, library, draw, seen):
    """Check physical witnesses, selected masks, matched constraints and split separation."""
    _, probes, invert, slot, arms = draw
    name = record["id"]
    domain = record["domain"]
    panel = {
        "domain": domain,
        "hypotheses": library,
        "apparatus": APPARATUS[domain],
        "probes": probes,
        "invert": invert,
    }
    if arms:
        expected = {"base": panel, "slot": slot, "arms": arms}
        check(encode(record["family"]) == encode(expected), f"{name} family or source mismatch")
    else:
        check(encode(record["panel"]) == encode(panel), f"{name} panel or source mismatch")
    common = [response(library, q, bit) for q, bit in zip(probes, invert, strict=True)]
    if arms:
        columns = {k: response(library, *v) for k, v in arms.items()}
        x, y, ctrl = (columns[k] for k in ("left", "right", "control"))
        old = blocks(common)
        refined = blocks(common + [x])
        check(old != refined == blocks(common + [y]), f"{name} unmatched refinement")
        check(old == blocks(common + [ctrl]) and len(ctrl) == len(x), f"{name} bad control")
        check(stratified(common, x, y, refined), f"{name} stratified histograms")
        check(any(len(g & x) != len(g & y) for g in old), f"{name} exchangeable arms")
        tables = {k: common[:slot] + [v] + common[slot:] for k, v in columns.items()}
        tables["base"] = common
    else:
        tables = {"random": common}
    for cols in tables.values():
        check(
            all(cols) and len({frozenset((c, ROWS - c)) for c in cols}) == len(cols),
            f"{name} redundant measurement",
        )
    packed = {arm: list(map(mask, cols)) for arm, cols in tables.items()}
    evaluated = {k: v for k, v in packed.items() if k not in ("base", "control")}
    check(encode(evaluated) == encode(record["columns"]), f"{name} outcome masks")
    inv = {k: fingerprint(cols) for k, cols in packed.items()}
    check(inv == record["invariants"], f"{name} invariant")
    check(seen.isdisjoint(inv.values()), f"{name} split collision")
    seen.update(inv.values())
    return evaluated


class Tree:
    """Plan on row signatures, keeping each row even when two signatures coincide."""

    def __init__(self, columns):
        self.rows = tuple(range(16))
        self.codes = [mask(j for j, col in enumerate(columns) if col >> i & 1) for i in self.rows]
        self.cells = [mask(i for i in self.rows if self.codes[i] == w) for w in self.codes]
        self.width = len(columns)
        self.branches = {}
        self.memo = {}
        self.tail = {}

    def forks(self, rows):
        if rows not in self.branches:
            result = {}
            for j in range(self.width):
                yes = tuple(i for i in rows if self.codes[i] >> j & 1)
                if 0 < len(yes) < len(rows):
                    result[j] = (yes, tuple(i for i in rows if i not in yes))
            self.branches[rows] = result
        return self.branches[rows]

    def force(self, pair, remaining, skip=-1):
        left, right = pair
        a, cost_a, _ = self.best(left, remaining - 1, skip)
        b, cost_b, _ = self.best(right, remaining - 1, skip)
        return a + b, cost_a + cost_b + len(left) + len(right)

    def best(self, rows, remaining, skip=-1):
        """Maximize certified rows, then minimize total purchases. Stopping is free."""
        key = (rows, remaining, skip)
        if key not in self.memo:
            splits = self.forks(rows)
            value = (0 if splits else len(rows), 0, -1)
            if remaining:
                for j, pair in splits.items():
                    if j == skip:
                        continue
                    won, cost = self.force(pair, remaining, skip)
                    if (won, -cost) > (value[0], -value[1]):
                        value = (won, cost, j)
            self.memo[key] = value
        return self.memo[key]

    def plan(self, budget, slot):
        """Audit all forced first actions and all fixed subsets in lexicographic order."""
        score, cost, _ = self.best(self.rows, budget)
        forced = [self.force(self.forks(self.rows)[j], budget) for j in range(self.width)]
        fixed, subset = -1, None
        for chosen in combinations(range(self.width), budget):
            selection = mask(chosen)
            projected = Counter(w & selection for w in self.codes)
            won = sum(
                projected[w & selection] == cell.bit_count()
                for w, cell in zip(self.codes, self.cells, strict=True)
            )
            if won > fixed:
                fixed, subset = won, selection
        # Omitting a probe restricts the actions, leaving the *full* target unchanged.
        never = self.best(self.rows, budget, slot)[0] if slot >= 0 else -1
        return {
            "q": [score] + [x for x, _ in forced],
            "cost": [cost] + [y for _, y in forced],
            "fixed": fixed,
            "subset": subset,
            "never": never,
            "cell": self.cells,
        }

    def entropy_tail(self, rows, remaining):
        key = (rows, remaining)
        if key not in self.tail:
            splits = self.forks(rows)
            won = 0 if splits else len(rows)
            if splits and remaining:
                chosen = max(splits.values(), key=lambda pair: min(map(len, pair)))
                won = sum(self.entropy_tail(group, remaining - 1) for group in chosen)
            self.tail[key] = won
        return self.tail[key]

    def classical(self, policy, rows, remaining, subset):
        splits = self.forks(rows)
        if policy == "oracle":
            return self.best(rows, remaining)[2]
        if policy == "fixed":
            return next((j for j in splits if subset >> j & 1), -1)

        def rank(j):
            children = splits[j]
            balance = min(map(len, children))
            if policy == "entropy":
                return balance
            if policy == "rollout":
                return sum(self.entropy_tail(g, remaining - 1) for g in children), balance
            counts = [Counter(self.codes[i] for i in g) for g in children]
            if policy == "classes":
                return min(map(len, counts))
            # Expected number of still indistinguishable cross-class pairs.
            return -sum(
                sum(c.values()) * sum(a * b for a, b in combinations(c.values(), 2)) for c in counts
            )

        return max(splits, key=rank, default=-1)

    def replay(self, policy, budget, plan, traces, live):
        """Walk the observed decision tree once, requiring a common action at each history."""

        def visit(rows, step):
            splits = self.forks(rows)
            action = traces[rows[0] * budget + step] if step < budget else -1
            if step < budget:
                if policy in CLASSICAL:
                    expected = self.classical(policy, rows, budget - step, plan["subset"])
                    check(action == expected, f"{policy} policy disagreement")
                else:
                    check((action != -1) == bool(splits), f"{policy} early or missing stop")
            if action == -1:
                survivors = mask(rows)
                for i in rows:
                    check(
                        all(a == -1 for a in traces[i * budget + step : (i + 1) * budget]),
                        f"{policy} action after stop",
                    )
                    check(live[i] == survivors, f"{policy} survivor mask")
                return (0 if splits else len(rows)), step * len(rows)
            check(action in splits, f"{policy} invalid measurement")
            check(
                all(traces[i * budget + step] == action for i in rows),
                f"{policy} action depends on hidden truth",
            )
            a, b = (visit(g, step + 1) for g in splits[action])
            return a[0] + b[0], a[1] + b[1]

        won, spent = visit(self.rows, 0)
        check(won <= plan["q"][0], "oracle ceiling exceeded")
        if policy == "oracle":
            check((won, spent) == (plan["q"][0], plan["cost"][0]), "oracle outcome")
        if policy == "fixed":
            check(won == plan["fixed"], "fixed outcome")
        return won, spent


def read_array(archive, key, shape, dtype):
    """Read the narrow integer/Unicode NPY v1 subset used in the saved paths."""
    with archive.open(f"{key}.npy") as stream:
        check(stream.read(8) == b"\x93NUMPY\x01\x00", f"{key} NPY format")
        size = int.from_bytes(stream.read(2), "little")
        check(0 < size <= 1024, f"{key} NPY header")
        header = ast.literal_eval(stream.read(size).decode("ascii"))
        check(header["shape"] == shape and header["fortran_order"] is False, f"{key} shape")
        kind = header["descr"]
        if dtype == "text":
            check(kind.startswith("<U") and 0 < int(kind[2:]) <= 128, f"{key} Unicode")
            width = 4 * int(kind[2:])
        else:
            check(kind == dtype, f"{key} integer dtype")
            width = int(kind[-1])
        length = prod(shape) * width
        raw = stream.read(length + 1)
        check(len(raw) == length, f"{key} byte count")
    if dtype == "text":
        return [
            raw[i : i + width].decode("utf-32-le").rstrip("\0") for i in range(0, length, width)
        ]
    values = array({"|i1": "b", "<i4": "i", "<u4": "I", "<i8": "q"}[dtype], raw)
    if sys.byteorder == "big":
        values.byteswap()
    return values


def policies():
    run = json.loads((ROOT / "experiments" / "run.json").read_text())
    check(
        run["seeds"] == [101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251],
        "training seed roster",
    )
    names = list(CLASSICAL) + [f"random:{r}" for r in range(8)]
    for seed in run["seeds"]:
        names.append(f"init:{seed}")
        for mode in run["modes"]:
            names.append(f"{mode}:{seed}")
            if mode == "smol":
                names.append(f"smol_init:{seed}")
    check(len(names) == len(set(names)) == 158, "policy roster")
    return names


def read_paths(path, menus, budget, arm):
    n = len(menus)
    names = policies()
    schema = {
        "ids": ((n,), "text"),
        "names": ((len(names),), "text"),
        "columns": ((n, 7), "<u4"),
        "slot": ((n,), "<i8"),
        "never": ((n,), "<i4"),
        "q": ((n, 8), "<i4"),
        "cost": ((n, 8), "<i4"),
        "fixed": ((n,), "<i4"),
        "subset": ((n,), "<i4"),
        "cell": ((n, 16), "<u4"),
        "traces": ((len(names), n, 16, budget), "|i1"),
        "live": ((len(names), n, 16), "<u4"),
    }
    with ZipFile(path) as z:
        check(sorted(z.namelist()) == sorted(f"{k}.npy" for k in schema), "NPZ members")
        data = {k: read_array(z, k, *args) for k, args in schema.items()}
    check(data["names"] == names, f"{path} policies or seeds")
    check(data["ids"] == [m["id"] for m in menus], f"{path} menu ids")
    check(list(data["columns"]) == [c for m in menus for c in m["columns"][arm]], f"{path} columns")
    check(
        list(data["slot"]) == [m.get("family", {}).get("slot", -1) for m in menus], f"{path} slots"
    )
    return data


def check_paths(tree, plan, data, index, budget, block=None):
    for key, expected in plan.items():
        if isinstance(expected, list):
            width = len(expected)
            actual = list(data[key][index * width : (index + 1) * width])
        else:
            actual = data[key][index]
        check(actual == expected, f"incorrect {key} in paths")
    n = len(data["ids"])
    checked = {}
    for j, name in enumerate(data["names"]):
        offset = (j * n + index) * 16
        traces = data["traces"][offset * budget : (offset + 16) * budget]
        live = data["live"][offset : offset + 16]
        # Learned and random policies share the same legality rules. Reuse a
        # replay only when actions and survivor masks agree at *every* truth.
        key = name if name in CLASSICAL else (tuple(traces), tuple(live))
        if key not in checked:
            checked[key] = tree.replay(name, budget, plan, traces, live)
        if block is not None:
            wins, cost = checked[key]
            best = plan["q"][0]
            forced = plan["q"][traces[0] + 1] if traces[0] >= 0 else 0
            check(wins <= forced <= best, f"{name} first-action bound")
            sizes = [s.bit_count() for s in live]
            unique = sizes.count(1)
            block[name].update(
                rows=16,
                success=wins,
                identified=unique,
                ambiguous=wins - unique,
                unresolved=16 - wins,
                tests=cost,
                regret=best - wins,
                optimal_root=16 * int(best == forced),
                first_regret=best - forced,
                later_regret=forced - wins,
                posterior_rows=sum(sizes),
            )
        yield name, checked[key]


def check_means(stream, keys, expected):
    """Check every emitted mean and reject missing, duplicated or renamed groups."""
    pending = set(expected)
    for row in csv.DictReader(stream):
        key = tuple(row[k] for k in keys)
        check(key in pending, f"duplicate or unknown summary {key}")
        pending.remove(key)
        totals = expected[key]
        for field, value in totals.items():
            if field != "rows":
                check(
                    abs(float(row[field]) - value / totals["rows"]) <= 1e-12,
                    f"incorrect mean {field} in {key}",
                )
        if "group" in keys:
            check(row["designs"] == "4", f"wrong design count {key}")
        else:
            check(row["panel"] == "study", f"wrong panel {key}")
            if "replicate" not in keys:
                check(
                    abs(float(row["per_test"]) - totals["success"] / totals["tests"]) <= 1e-12,
                    f"wrong yield per test {key}",
                )
    check(not pending, f"missing {len(pending)} summary rows")
    return len(expected)


def verify_means(folder, blocks):
    """First collapse the four designs and all arms of a source library.

    Every group must have the same denominator within a cohort, so accumulating
    the integer numerators gives equal group weights without rounding.
    """
    groups, modes, seeds = (defaultdict(Counter) for _ in range(3))
    for (cohort, budget, group), by_name in blocks.items():
        for name, totals in by_name.items():
            count = 128 if cohort.endswith("-paired") else 64
            check(totals["rows"] == count, f"unbalanced source group {cohort} {group}")
            mode, _, seed = name.partition(":")
            groups[cohort, group, mode].update(totals)
            for label in (budget, "avg"):
                modes[cohort, label, mode].update(totals)
                seeds[cohort, label, mode, seed].update(totals)
    counts = {}
    for name, keys, expected in (
        ("groups", ("cohort", "group", "policy"), groups),
        ("policies", ("cohort", "budget", "policy"), modes),
        ("seedwise", ("cohort", "budget", "policy", "replicate"), seeds),
    ):
        with (folder / f"{name}.csv").open(newline="", encoding="utf-8") as f:
            counts[name] = check_means(f, keys, expected)
    return counts


def verify_cohort(data, domain, kind, source, indices, seen, screen):
    cohort = f"{domain}-{kind}"
    menus = list(records(data / f"{cohort}.jsonl.gz"))
    groups = len(indices) // 16
    check(len(menus) == 4 * groups, f"{cohort} incomplete cohort")
    paired = kind == "paired"
    for g in range(groups):
        key = f"{cohort}-{g:02d}"
        ids = indices[16 * g : 16 * (g + 1)]
        library = [source[i] for i in ids]
        selections = draws(key, instruments(domain, library, kind), paired)
        for j, menu in enumerate(menus[4 * g : 4 * (g + 1)]):
            metadata = {
                "id": f"{key}-{j}",
                "archive_indices": ids,
                "group": g,
                "design": j,
                "domain": domain,
                "kind": kind,
                "n": 16,
                "m": 6,
                "budget": 3,
            }
            expected_keys = metadata.keys() | {
                "columns",
                "invariants",
                "family" if paired else "panel",
            }
            check(set(menu) == expected_keys, f"{key} unexpected menu fields")
            check(
                encode({k: menu[k] for k in metadata}) == encode(metadata),
                f"{key} group or identity",
            )
            draw = next(selections, None)
            check(draw is not None, f"{key} exceeded 128 proposal passes")
            verify_menu(menu, library, draw, seen)
        screen.append(
            {
                "cohort": cohort,
                "group": g,
                "archive_indices": ids,
                "passes": draw[0],
                "proposed": 4,
                "collisions": 0,
                "accepted": 4,
            }
        )
    return menus


def score(menus, paths, digest, summaries):
    cohort = menus[0]["id"].rsplit("-", 2)[0]
    results = {}
    for arm in sorted(menus[0]["columns"]):
        saved = {}
        for budget in (3, 4):
            if paths is not None:
                path = paths / f"{cohort}-{budget}-{arm}.npz"
                saved[budget] = read_paths(path, menus, budget, arm)
            results[f"{budget}-{arm}"] = {
                "rows": 16 * len(menus),
                "singleton_rows": 0,
                "solved": 0,
                "cost": 0,
                "fixed": 0,
            }
        for index, menu in enumerate(menus):
            tree = Tree(menu["columns"][arm])
            slot = menu.get("family", {}).get("slot", -1)
            for budget in (3, 4):
                plan = tree.plan(budget, slot)
                digest.update(encode([menu["id"], arm, budget, plan]) + b"\n")
                item = results[f"{budget}-{arm}"]
                item["singleton_rows"] += sum(c.bit_count() == 1 for c in plan["cell"])
                item["solved"] += plan["q"][0]
                item["cost"] += plan["cost"][0]
                item["fixed"] += plan["fixed"]
                if saved:
                    block = None
                    if summaries is not None:
                        block = summaries[cohort, str(budget), str(menu["group"])]
                    try:
                        for name, (wins, cost) in check_paths(
                            tree, plan, saved[budget], index, budget, block
                        ):
                            policy = name.split(":")[0]
                            totals = item.setdefault("policies", {}).setdefault(policy, Counter())
                            totals.update(solved=wins, cost=cost, rows=16)
                    except ValueError as exc:
                        raise ValueError(f"{menu['id']} {arm} budget {budget} {exc}") from exc
    return results


def audit(data, paths=None, tables=None):
    check(paths is not None or tables is None, "--tables requires --paths")
    if paths is not None and tables is None and (paths.parent / "tables").is_dir():
        tables = paths.parent / "tables"
    summaries = None
    if tables is not None:
        for name in ("groups", "policies", "seedwise"):
            check((tables / f"{name}.csv").is_file(), f"missing {name}.csv")
        summaries = defaultdict(lambda: defaultdict(Counter))
    sources = read_sources()
    cohorts = [f"{domain}-{kind}" for domain in sources for kind in KINDS]
    check(
        {p.name for p in data.glob("*.jsonl.gz")} == {f"{c}.jsonl.gz" for c in cohorts},
        "expected exactly six recording cohorts",
    )
    if paths is not None:
        required = {
            f"{c}-{b}-{a}.npz"
            for c in cohorts
            for b in (3, 4)
            for a in (("left", "right") if c.endswith("paired") else ("random",))
        }
        check(
            {p.name for p in paths.glob("*.npz")} == required, "expected 16 complete path archives"
        )
    seen = exclusions()
    prior = len(seen)
    digest = hashlib.sha256()
    report, screen, omitted = {}, [], {}
    counts = Counter()
    for domain, seed in (("airfoil", 472131), ("iras", 472132)):
        source = sources[domain]
        indices = list(range(len(source)))
        Random(seed).shuffle(indices)
        omitted[domain] = indices[len(indices) // 16 * 16 :]
        for kind in KINDS:
            menus = verify_cohort(data, domain, kind, source, indices, seen, screen)
            report[f"{domain}-{kind}"] = score(menus, paths, digest, summaries)
            n = len(menus)
            arms = n * len(menus[0]["columns"])
            counts.update(
                menus=n,
                arms=arms,
                evaluated_bits=arms * 7 * 16,
                thresholds=n * (9 if kind == "paired" else 7),
                plans=2 * arms,
                forced=2 * 7 * arms,
                rows=2 * 16 * arms,
            )
    receipt = json.loads((data / "screen.json").read_text(), object_pairs_hook=unique)
    check(encode(receipt) == encode(screen), "screening log disagrees with replay")
    counts.update(prior_invariants=prior, recording_invariants=len(seen) - prior)
    counts["trajectories"] = counts["rows"] * len(policies()) if paths is not None else 0
    return {
        "source_sha256": HASHES,
        "source_rows": {"airfoil": 1503, "iras": len(sources["iras"])},
        "source_groups": {name: len(rows) // 16 for name, rows in sources.items()},
        "omitted_indices": omitted,
        "counts": counts,
        "plans_sha256": digest.hexdigest(),
        "paths_checked": paths is not None,
        "mean_rows_checked": verify_means(tables, summaries) if tables is not None else {},
        "cohorts": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--paths", type=Path, help="Check all saved plans and replay all trajectories"
    )
    parser.add_argument(
        "--tables", type=Path, help="Require and check group, policy and seed means with --paths"
    )
    args = parser.parse_args()
    print(json.dumps(audit(args.data, args.paths, args.tables), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
