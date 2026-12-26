"""Recheck every named response, cohort boundary and matched projection."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import gzip
import json
import subprocess
import sys

from tools.optical_replay import replay

from .inputs import ARMS, DATA, ROOT, canonical, checked, details, digest, require, rows


def breakpoints(table):
    """For each name, the label set of its complete response class."""
    by_word = {}
    for i, w in enumerate(table):
        by_word.setdefault(w, []).append(i)
    return tuple(tuple(by_word[w]) for w in table)


def distance(table, width):
    """Canonical row-distance signature of this multiset of binary words."""
    vectors = sorted(sorted((x ^ y).bit_count() for x in table) for y in table)
    return digest((width, vectors))


def raw_words(n, cols):
    require(
        all(type(x) is int and 0 <= x < 1 << n for x in cols), "malformed responses"
    )
    return tuple(sum(((x >> i) & 1) << j for j, x in enumerate(cols)) for i in range(n))


def system(obj):
    return digest([obj["apparatus"], sorted(obj["hypotheses"], key=canonical)])


def exclusions():
    """Check the earlier input roster and rebuild the two collision indexes."""
    _, receipt = details()
    seen, devices = set(), set()
    require(len(receipt["exclude"]) == 35, "old cohort count")
    for path, expected in receipt["exclude"].items():
        file = ROOT / path
        checked(file, expected)
        with gzip.open(file, "rt", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                entries = item["contexts"].values() if "contexts" in item else (item,)
                for rec in entries:
                    for arm, cols in rec["columns"].items():
                        table = raw_words(item["n"], cols)
                        key = distance(table, len(cols))
                        if "invariants" in rec:
                            require(
                                key == rec["invariants"][arm],
                                "old response signature",
                                path,
                            )
                        seen.add(key)
                if "system" in item:
                    devices.add(item["system"])
                else:
                    devices.add(system(item["panel"]))
    return seen, devices


def flatten(record):
    """Use six common readings followed by the three alternatives."""
    base = record["family"]["base"]
    s = record["family"]["slot"]
    require(
        record["domain"] == base["domain"] and len(base["hypotheses"]) == 16, "library"
    )
    require(len(base["probes"]) == len(base["invert"]) == 6, "base width")
    require(type(s) is int and s in range(7), "slot")
    probes, flips = list(base["probes"]), list(base["invert"])
    require(set(record["family"]["arms"]) == set(ARMS[1:]), "arms")
    common = record["columns"]["base"]
    require(len(common) == 6, "base response width")
    all_cols = common[:]
    for a in ARMS[1:]:
        p, flip = record["family"]["arms"][a]
        probes.append(p)
        flips.append(flip)
        cols = record["columns"][a]
        require(
            len(cols) == 7 and cols[:s] + cols[s + 1 :] == common,
            "changed a shared response",
        )
        all_cols.append(cols[s])
    joined = dict(base, probes=probes, invert=flips)
    return joined, raw_words(16, all_cols)


def chip(panel):
    """Evaluate gate values across all sixteen faults at once."""
    setup = panel["apparatus"]
    prefix = setup["inputs"]
    ones = (1 << 16) - 1
    faults = panel["hypotheses"]
    result = [0] * 16
    for j, (p, inv) in enumerate(zip(panel["probes"], panel["invert"], strict=True)):
        values = [ones if p["vector"] >> pin & 1 else 0 for pin in range(prefix)]
        for idx, (op, left, right) in enumerate(setup["gates"], prefix):
            u, v = values[left], values[right]
            drive_zero, drive_one = 0, 0
            for r, fault in enumerate(faults):
                if fault["site"] != idx:
                    continue
                mask = 1 << r
                if "stuck" in fault:
                    if fault["stuck"]:
                        drive_one |= mask
                    else:
                        drive_zero |= mask
                elif fault["pin"] == 0:
                    u = (u & ~mask) | (values[fault["source"]] & mask)
                else:
                    v = (v & ~mask) | (values[fault["source"]] & mask)
            gate = {"and": u & v, "or": u | v, "xor": u ^ v}[op]
            values.append((gate & ~drive_zero) | drive_one)
        for r in range(16):
            result[r] |= ((values[p["wire"]] >> r & 1) ^ inv) << j
    return tuple(result)


def light(panel):
    """Direct complex field sum, then the separate pair-displacement implementation."""
    roots = (1, -1j, -1, 1j)
    results = []
    for mask in panel["hypotheses"]:
        values = []
        for p, invert in zip(panel["probes"], panel["invert"], strict=True):
            field = sum(
                w * roots[(x * p["u"] + y * p["v"]) % 4] for x, y, w in mask["sites"]
            )
            field += complex(*p["ref"])
            power = (field * field.conjugate()).real
            require(power.is_integer(), "noninteger field norm")
            values.append(int(power > p["cut"] + 0.5) ^ invert)
        results.append(values)
    require(results == replay(panel), "field and pair-displacement disagreement")
    return tuple(sum(bit << j for j, bit in enumerate(a)) for a in results)


def inspect(record):
    """Test geometry before doing any policy calculations."""
    panel, archived = flatten(record)
    measured = light(panel) if panel["domain"] == "optics" else chip(panel)
    require(archived == measured, "response changed", record["id"])
    s = record["family"]["slot"]
    base = record["family"]["base"]
    require(record["system"] == system(base), "system signature")
    grids = []
    for arm in ARMS:
        cols = record["columns"][arm]
        table = raw_words(16, cols)
        require(
            distance(table, len(cols)) == record["invariants"][arm],
            "response signature",
        )
        keys = set()
        for col in cols:
            key = min(col, col ^ 65535)
            require(key and key not in keys, "constant or duplicate")
            keys.add(key)
        grids.append(table)

    old, left, right, control = map(breakpoints, grids)
    require(old == control and left == right and left != old, "name partitions")
    for i in range(16):
        require(set(left[i]) <= set(old[i]), "not a refinement")
    x, y, c = (record["columns"][a][s] for a in ARMS[1:])
    require(x.bit_count() == c.bit_count() and x not in (y, y ^ 65535), "sensor cut")
    require(
        any(sum((x >> i & 1) - (y >> i & 1) for i in group) for group in set(old)),
        "change absorbed by permutations within ordinary response classes",
    )
    for i, j in combinations(range(7), 2):
        target = (1 << i) | (1 << j)

        def paired(table):
            return Counter(
                (word & target, len(left[z])) for z, word in enumerate(table)
            )

        require(paired(grids[1]) == paired(grids[2]), "unmatched stratified pair")
    return digest(archived)


def iverilog(key, n):
    """Independent HDL simulation of 9 probes per fault. Check all 27 archived positions."""
    run = subprocess.run(
        [
            sys.executable,
            "-BS",
            "-m",
            "tools.verilog_replay",
            DATA / (key + ".jsonl.gz"),
            "--check",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    require(run.returncode == 0, "Icarus replay failed", run.stderr)
    report = json.loads(run.stdout)
    require(
        report == dict(records=n, panels=4 * n, responses=n * 16 * 27),
        "Icarus totals",
        key,
    )
    return report


def physical(verilog=False):
    specs, metadata = details()
    seen, devices = exclusions()
    result = dict(
        exclusion_files=35,
        old_invariants=len(seen),
        old_systems=len(devices),
        cohorts={},
    )
    for name, spec in specs.items():
        records = rows(name)
        stamps = []
        changes = Counter()
        for record in records:
            require(record["system"] not in devices, "earlier system", record["id"])
            keys = set(record["invariants"].values())
            require(keys.isdisjoint(seen), "earlier response signature", record["id"])
            devices.add(record["system"])
            seen.update(keys)
            changes[record["family"]["slot"]] += 1
            stamps.append(inspect(record))
        n = spec["count"]
        result["cohorts"][name] = dict(
            source=metadata["generated"][name]["logical"],
            systems=n,
            panels=4 * n,
            distinct_measurement_positions=9 * 16 * n,
            archived_positions=27 * 16 * n,
            offered_positions=14 * 16 * n,
            folded_digest=digest(stamps),
            slot_counts=[changes[j] for j in range(7)],
        )
        if spec["domain"] == "circuit" and verilog:
            result["cohorts"][name]["icarus"] = iverilog(name, n)
    return result
