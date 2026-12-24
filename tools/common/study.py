"""Produce or independently check the two planning stress studies.

The default checker reads public columns, deployed actions and proof objects.
It does not load optimizer scores, posterior labels or stored optimal values.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from time import process_time

from .check import check, require, score_deployment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STRESS = {"stress-circuit": (3, 128, 7), "stress-optics": (4, 80, 8)}
MODES = ("capacity", "packing")


def fields():
    seeds = json.loads((ROOT / "experiments/run.json").read_text())["seeds"]
    require(len(set(seeds)) == len(seeds) == 12, "seed count")
    tags = ("smol", "smol_init", "smol_standard", "smol_ordinary", "smol_summary")
    base = ["entropy", "classes", "ec2", "last"]
    base += [f"{tag}:{s}" for s in seeds for tag in tags]
    return (
        base
        + ["step_" + label for label in base]
        + ["step_classical"]
        + [f"step_hybrid:{s}" for s in seeds]
    )


def inputs(folder, name):
    """Bind the decoded actions to externally supplied test tables. No q inputs."""
    import numpy as np

    b, systems, m = STRESS[name]
    labels = fields()
    with gzip.open(folder / "datasets" / (name + ".jsonl.gz")) as f:
        tasks = [json.loads(row) for row in f]
    ids = [f"{name}-{i:05d}" for i in range(systems)]
    require([row["id"] for row in tasks] == ids, "apparatus identities")
    traces = []
    for arm in ("left", "right"):
        with np.load(
            folder / "lookahead/paths" / f"{name}-{b}-{arm}.npz", allow_pickle=False
        ) as raw:
            require(
                raw["ids"].tolist() == ids and raw["names"].tolist() == labels,
                "unmatched deployments",
            )
            require(
                raw["columns"].tolist() == [r["columns"][arm] for r in tasks],
                "menu predictions differ",
            )
            x = raw["traces"]
            require(
                x.dtype.kind == "i" and x.shape == (len(labels), systems, 16, b), "action archive"
            )
            traces.append(x)
    for i, task in enumerate(tasks):
        require((task["n"], task["m"], task["budget"]) == (16, m - 1, b), "base size")
        cols = [task["columns"][a] for a in ("left", "right")]
        require(all(len(arm) == m for arm in cols), "effective width")
        require(sum(c != d for c, d in zip(*cols, strict=True)) == 1, "menu substitution")
        problem = {"n": 16, "budget": b, "columns": cols}
        yield ids[i], problem, [[x[j, i].tolist() for x in traces] for j in range(len(labels))]


def dynamic(problem, shortcut):
    """Independent unpruned memoized action search. State counts omit shared roots."""
    n, b = problem["n"], problem["budget"]
    full = (1 << n) - 1
    expanded = visited = 0
    per_arm = []

    def evaluate(cols):
        nonlocal expanded, visited
        signatures = [tuple(c >> i & 1 for c in cols) for i in range(n)]
        blocks = tuple(
            sum(1 << i for i, s in enumerate(signatures) if s == t) for t in set(signatures)
        )
        rep = tuple(s & -s for s in blocks)

        @cache
        def value(u, h):
            nonlocal expanded
            if not u:
                return 0
            if any(u & s == u for s in blocks):
                return u.bit_count()
            if not h:
                return 0
            if shortcut and sum(bool(bit & u) for bit in rep) <= h + 1:
                return u.bit_count()
            expanded += 1
            best = 0
            for test in cols:
                left = u & test
                if left and left != u:
                    best = max(best, value(left, h - 1) + value(u ^ left, h - 1))
            return best

        per_arm.append([value(c, b - 1) + value(full ^ c, b - 1) for c in cols])
        visited += value.cache_info().currsize
        value.cache_clear()

    for cols in problem["columns"]:
        evaluate(cols)
    return {
        "by_action": list(map(sum, zip(*per_arm, strict=True))),
        "expanded": expanded,
        "visited": visited,
    }


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def timed(counter, name, fun, *args, **kwargs):
    t = process_time()
    out = fun(*args, **kwargs)
    counter[name] += process_time() - t
    return out


def earn(problem, variants, deployments):
    """One exact integer common ceiling suffices to adjudicate every deployed pair."""
    require(set(variants) == set(MODES), "certificate types")
    totals = {}
    results = {}
    for mode, data in variants.items():
        cert = data["proof"]
        require(cert["packing"] == (mode == "packing"), "proof type")
        bounds = check(problem, cert)
        require(bounds["lower"] == bounds["upper"], "common ceiling not established")
        first = check(problem, dict(cert, expand=[]))
        totals[mode] = bounds["upper"]
        results[mode] = {
            "initial": first["upper"],
            "expanded": bounds["expanded"],
            "visited": bounds["visited"],
        }
    require(len(set(totals.values())) == 1, "bound disagreement")
    scores = [score_deployment(problem, d) for d in deployments]
    return next(iter(totals.values())), scores, results


def create(problem, timers):
    from .search import generate

    benchmark = {}
    for mode, shortcut in (("full", False), ("guaranteed", True)):
        benchmark[mode] = timed(timers, mode, dynamic, problem, shortcut)
    exact = benchmark["full"]["by_action"]
    require(exact == benchmark["guaranteed"]["by_action"], "DP controls differ")
    variants = {}
    for mode in MODES:
        proof, info = timed(timers, "search_" + mode, generate, problem, packing=mode == "packing")
        checked = timed(timers, "check_" + mode, check, problem, proof)
        require(max(exact) == info["lower"] == info["upper"], "producer missed optimum")
        require(
            all(x <= y for x, y in zip(exact, checked["by_action"], strict=True)),
            "incorrect first-action upper bound",
        )
        variants[mode] = {"proof": proof, "search": info}
    return {"methods": variants, "benchmark": benchmark}


def report(rows, labels, summary):
    aggregate = defaultdict(Counter)
    deployments = defaultdict(Counter)
    for row in rows:
        common = row["common"]
        for mode, data in row["checks"].items():
            aggregate[mode].update(data)
            aggregate[mode]["tight_without_expansion"] += int(data["initial"] == common)
            aggregate[mode]["search_expanded"] += row["methods"][mode]["search"]["generated"]
            aggregate[mode]["search_visited"] += row["methods"][mode]["search"]["visited"]
        for mode, data in row["benchmark"].items():
            for key in ("expanded", "visited"):
                aggregate[mode][key] += data[key]
        for name, counts in zip(labels, row["scores"], strict=True):
            d = deployments[name.split(":")[0]]
            d["pairs"] += 1
            d["total"] += sum(counts)
            d["common"] += common
            d["strict"] += int(sum(counts) > common)
            d["tie"] += int(sum(counts) == common)
            for mode, x in row["checks"].items():
                d["strict_initial_" + mode] += int(sum(counts) > x["initial"])
    for data in deployments.values():
        data["gain"] = (data["total"] - data["common"]) / (32 * data["pairs"])
    summary.update(
        systems=len(rows),
        pairs=len(rows) * len(labels),
        common=sum(r["common"] for r in rows),
        states=dict(aggregate),
        deployments=dict(deployments),
    )


def write_bundle(path, rows):
    lines = "\n".join(json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows)
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as out:
        out.write((lines + "\n").encode("ascii"))


def run(folder, target, build=False):
    labels = fields()
    all_rows = []
    summary = {"names": labels}
    timers = {}
    if build:
        target.mkdir(exist_ok=True, parents=True)
    else:
        with gzip.open(target / "certificates.jsonl.gz") as file:
            source = iter([json.loads(item) for item in file])
    for name in STRESS:
        timers[name] = Counter()
        rows = []
        t = process_time()
        for system, problem, deployments in inputs(folder, name):
            binding = digest([system, problem, labels, deployments])
            if build:
                entry = dict(id=system, binding=binding, **create(problem, timers[name]))
            else:
                entry = next(source)
                require(entry["id"] == system and entry["binding"] == binding, "changed input")
            common, scores, checks = earn(problem, entry["methods"], deployments)
            record = {"common": common, "scores": scores, "checks": checks}
            if build:
                entry.update(record)
            else:
                require(all(entry[k] == v for k, v in record.items()), "invalid archived score")
            rows.append(entry)
            if len(rows) % 32 == 0:
                print(name, len(rows), "checked", round(process_time() - t, 3), "cpu s", flush=True)
        summary[name] = {}
        report(rows, labels, summary[name])
        print(name, summary[name]["deployments"]["step_hybrid"], flush=True)
        all_rows.extend(rows)
    output = target / "summary.json"
    if build:
        write_bundle(target / "certificates.jsonl.gz", all_rows)
        output.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf8")
        return timers
    require(next(source, None) is None, "extra certificate")
    require(summary == json.loads(output.read_text(encoding="utf8")), "summary mismatch")
    print("Verified", len(all_rows), "ceilings and", len(labels) * len(all_rows), "pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--evidence", type=Path, default=HERE)
    parser.add_argument(
        "--build",
        action="store_true",
        help="also regenerate proof and full DP comparison, use with --evidence",
    )
    opts = parser.parse_args()
    if opts.build and opts.evidence.resolve() == HERE:
        parser.error("use --evidence with a scratch directory when rebuilding")
    stats = run(opts.results, opts.evidence, opts.build)
    if stats:
        print(json.dumps(stats, indent=2))
