"""Exact attribution of certification losses to steps of deployed policies."""

from __future__ import annotations

import argparse
import csv
import ctypes as C
import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import numpy as np

from . import provenance as ref
from . import stats
from .census import write_table
from .merge import write_npz

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "prefix.cpp"
LIB = HERE.parent / "work/native/prefix.so"
STAGES = ("first", "middle", "last")
CONTROLS = ("smol_init", "smol_standard", "smol_ordinary", "entropy", "rollout")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def build():
    LIB.parent.mkdir(parents=True, exist_ok=True)
    temp = LIB.with_suffix(f".{os.getpid()}.so")
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-fPIC",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            str(SOURCE),
            "-o",
            str(temp),
        ],
        check=True,
    )
    temp.replace(LIB)


@cache
def library():
    require(
        LIB.is_file() and LIB.stat().st_mtime_ns >= SOURCE.stat().st_mtime_ns,
        "build the replay with python -m experiments.prefix --build",
    )
    fn = C.CDLL(str(LIB)).price
    fn.argtypes = [C.c_int] * 5 + [C.c_void_p] * 6
    fn.restype = C.c_int
    return fn


def measure(d):
    actions = d["traces"]
    require(actions.ndim == 4 and d["columns"].ndim == 2, "path axes")
    k, p, n, b = actions.shape
    m = d["columns"].shape[1]
    fields = (
        ("columns", (p, m), np.uint32),
        ("cell", (p, n), np.uint32),
        ("traces", (k, p, n, b), np.int8),
        ("live", (k, p, n), np.uint32),
        ("q", (p, m + 1), np.int32),
    )
    arrays = []
    for key, shape, dtype in fields:
        x = d[key]
        require(x.shape == shape and x.dtype == dtype, f"invalid dimensions or type for {key}")
        arrays.append(np.require(x, requirements=["C", "A"]))
    require(
        1 <= n <= 24 and 1 <= m <= 25 and 1 <= k <= 10000 and 1 <= p <= 100000 and 1 <= b <= 8,
        "batch size",
    )
    h = np.empty((k, p, b + 1), np.uint8)
    rc = library()(n, m, b, p, k, *(a.ctypes.data for a in (*arrays, h)))
    require(rc == 0, f"inconsistent policy or evidence ({rc})")
    require(np.all(h[:, :, 1:] <= h[:, :, :-1]), "nonmonotone switch scores")
    require(np.array_equal(h[:, :, -1], (d["live"] == d["cell"]).sum(2)), "final score changed")
    return h


def collect(folder, check):
    run, spec = ref.design()
    ledger = ref.validate_ledger(ref.RESULTS, None)
    manifest = {}
    for name, cfg in spec.items():
        for budget in run["horizons"]:
            for arm in ref.arms(cfg):
                f = f"{name}-{budget}-{arm}.npz"
                path = folder / "data" / f
                d, sha = ref.load_archive(ref.RESULTS / "paths" / f)
                ref.identity(d, run, name, cfg, budget, arm, run["seeds"])
                require(sha == ledger["archives"][f]["sha256"], f"source changed for {f}")
                h = measure(d)
                actors = d["names"].tolist()
                require(
                    np.array_equal(h[actors.index("fixed"), :, -1], d["fixed"]), "wrong fixed count"
                )
                require(
                    np.array_equal(h[actors.index("oracle"), :, -1], d["q"][:, 0]), "wrong optimum"
                )
                require(not check or path.is_file(), "missing prefix archive")
                write_npz(path, h=h, names=d["names"], ids=d["ids"])
                manifest[f] = dict(
                    source=sha,
                    counts=ref.sha(h.tobytes()),
                    episodes=d["live"].size,
                    systems=h.shape[1],
                    policies=h.shape[0],
                    budget=budget,
                )
                print(f, h.shape, flush=True)
    require(
        len(manifest) == 76 and sum(v["episodes"] for v in manifest.values()) == 29203456,
        "incomplete roster",
    )
    receipt = dict(
        archives=manifest,
        source=ref.sha(SOURCE.read_bytes()),
        plan=ref.sha((HERE / "PREFIX.md").read_bytes()),
    )
    dest = folder / "evaluation.json"
    content = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    if check or dest.exists():
        require(dest.read_text() == content, "analysis receipt mismatch")
    else:
        with dest.open("x") as out:
            out.write(content)


def summaries(folder, check):
    run, spec = ref.design()
    roster = ref.roster(run, run["seeds"])
    entry = json.loads((folder / "evaluation.json").read_bytes())
    with (ref.RESULTS / "tables/policies.csv").open() as f:
        reference = {
            (r["cohort"], r["budget"], r["policy"]): r
            for r in csv.DictReader(f)
            if r["panel"] == "study"
        }
    means = []
    seedwise = []
    contrasts = []
    groups = stats.groups(roster)
    for name, cfg in spec.items():
        trials = []
        ids = None
        for budget in run["horizons"]:
            samples = []
            for arm in ref.arms(cfg)[:2]:
                label = f"{name}-{budget}-{arm}.npz"
                with np.load(folder / "data" / label, allow_pickle=False) as d:
                    h = d["h"]
                    require(
                        h.dtype == np.uint8 and h.shape == (len(roster), cfg["count"], budget + 1),
                        "shape",
                    )
                    require(
                        d["names"].tolist() == roster
                        and (ids is None or np.array_equal(ids, d["ids"])),
                        "changed roster or order",
                    )
                    ids = d["ids"]
                    require(
                        entry["archives"][label]["counts"] == ref.sha(h.tobytes()),
                        "count data changed",
                    )
                    x = h.astype(np.int32)
                    samples.append(
                        np.stack(
                            (
                                x[:, :, 0] - x[:, :, 1],
                                x[:, :, 1] - x[:, :, -2],
                                x[:, :, -2] - x[:, :, -1],
                                x[:, :, -1],
                            ),
                            axis=-1,
                        )
                    )
            trials.append((str(budget), sum(samples)))
        for size, stage in [*trials, ("avg", trials[0][1] + trials[1][1])]:
            unit = cfg["n"] * len(samples) * (2 if size == "avg" else 1)
            for method, idx in groups.items():
                a, b, c, success = stage[idx].sum((0, 1), dtype=np.int64) / (
                    unit * len(idx) * cfg["count"]
                )
                for position in idx:
                    counts = stage[position].sum(0, dtype=np.int64)
                    denominator = unit * cfg["count"]
                    seedwise.append(
                        dict(
                            cohort=name,
                            budget=size,
                            policy=method,
                            replicate=roster[position].partition(":")[2],
                            first=counts[0] / denominator,
                            middle=counts[1] / denominator,
                            last=counts[2] / denominator,
                            success=counts[3] / denominator,
                            reference=counts.sum() / denominator,
                        )
                    )
                src = reference[name, size, method]
                require(
                    abs(success - float(src["success"])) < 1e-11
                    and abs(a - float(src["first_regret"])) < 1e-11
                    and abs(b + c - float(src["later_regret"])) < 1e-11,
                    "stage mismatch",
                )
                means.append(
                    dict(
                        cohort=name,
                        budget=size,
                        policy=method,
                        first=a,
                        middle=b,
                        last=c,
                        success=success,
                        reference=success + a + b + c,
                    )
                )
            for other in CONTROLS:
                gap = stage[groups[other]] - stage[groups["smol"]]
                total = -gap[:, :, 3]
                require(
                    np.array_equal(gap[:, :, :3].sum(axis=2), total),
                    "telescoping failed",
                )
                for key, x in zip(
                    (*STAGES, "total"), (*np.moveaxis(gap[:, :, :3], 2, 0), total), strict=True
                ):
                    by_seed = x.sum(axis=1, dtype=np.int64) / (unit * x.shape[1])
                    row = dict(
                        cohort=name,
                        budget=size,
                        a="smol",
                        b=other,
                        stage=key,
                        diff=x.sum(dtype=np.int64) / (unit * x.size),
                        positive=int((by_seed > 0).sum()),
                        systems=x.shape[1],
                        seeds=x.shape[0],
                        by_seed=" ".join(format(v, ".14g") for v in by_seed),
                        level="",
                        lo="",
                        hi="",
                    )
                    if name == "optics":
                        row.update(stats.interval(x / unit))
                    contrasts.append(row)
    for key, rows in (("policies", means), ("seedwise", seedwise), ("contrasts", contrasts)):
        file = folder / f"{key}.csv"
        require(not check or file.is_file(), "missing table")
        write_table(rows, file)
        print(key, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--build", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--tables-only", action="store_true")
    a = p.parse_args()
    if a.build:
        build()
    if a.folder:
        if not a.tables_only:
            collect(a.folder, a.check)
        summaries(a.folder, a.check)
    elif not a.build:
        p.error("provide an output folder or --build")
