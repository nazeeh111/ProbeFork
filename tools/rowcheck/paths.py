"""Recompute the coverage study from the 76 original path archives.

Needs NumPy 2 and a C++17 compiler. Does not import the benchmark, study code,
or its diagnostics. Optionally compare every coverage array and both CSVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .verify import check

ROOT = Path(__file__).resolve().parents[2]
STATES = ("impossible", "costly", "optional", "mandatory")
PIN = "f24dd37a6900e62f353432fd9efee7f83e80e71ef5cc9d4889f8c67b88db549a"


def compile_solver(folder):
    path = Path(folder) / "spectrum"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O2",
            str(Path(__file__).with_name("spectrum.cpp")),
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


def spectrum(executable, columns, n, budget):
    p, m = columns.shape
    source = f"{n} {m} {budget} {p}\n" + " ".join(map(str, columns.ravel()))
    result = subprocess.run(
        [str(executable)], input=source, stdout=subprocess.PIPE, check=True, text=True
    )
    data = np.fromstring(result.stdout, dtype=np.int32, sep=" ").reshape(p, 2 + 4 * n + (1 << m))
    cell, depth, solve, miss, reach = np.split(data[:, 2:], np.arange(1, 5) * n, axis=1)
    return data[:, 0], data[:, 1], cell, depth, solve, miss, reach


def decisions(traces, columns, cells, reach):
    """Replay actions. Consult only extendible fixed projections at each prefix."""
    k, p, n, b = traces.shape
    full = (1 << n) - 1
    mask = np.full((k, p, n), full, np.uint32)
    bits = 1 << np.arange(n, dtype=np.uint32)
    menus = np.arange(p)[:, None]
    subset = np.zeros_like(mask)
    stopped = np.zeros_like(mask, bool)
    first = np.full_like(mask, -1, dtype=np.int8)
    first[:, (reach[:, :1] & bits) == 0] = 0
    for j in range(b):
        action = traces[..., j]
        check(action.min() >= -1 and action.max() < columns.shape[1], "illegal action")
        active = action >= 0
        check(not np.any(active & stopped), "resumed after stop")
        # Compare each candidate with the lowest numbered candidate sharing
        # its complete public transcript. This also applies to early stops.
        representative = np.bitwise_count((mask & -mask) - 1)
        check(
            np.array_equal(action, np.take_along_axis(action, representative, axis=2)),
            "choice depends on unavailable observations",
        )
        stopped |= ~active
        chosen = columns[menus, action]
        kept = mask & np.where(chosen & bits, chosen, full ^ chosen)
        check(not np.any(active & (mask == kept)), "nonsplitting purchase")
        mask = np.where(active, kept, mask)
        subset |= np.where(active, 1 << np.maximum(0, action).astype(np.uint32), 0)
        possible = (reach[menus, subset] & bits) != 0
        first[(first == -1) & ~possible] = j + 1
    certified = mask == cells
    check(not np.any(certified & (first >= 0)), "success after impossibility")
    unresolved = ~certified & (first == -1)
    check(not np.any(unresolved & ~stopped), "unattributed miss")
    first[unresolved] = b + 1
    return mask, first


def reconstruct(binary, data):
    traces = data["traces"]
    _, _, n, b = traces.shape
    optimum, fixed, cells, depth, solve, miss, reach = spectrum(binary, data["columns"], n, b)
    check(np.array_equal(optimum, data["q"][:, 0]), "adaptive value")
    check(np.array_equal(fixed, data["fixed"]), "fixed value")
    check(np.array_equal(cells, data["cell"]), "target partition")
    live, first = decisions(traces, data["columns"], cells, reach)
    check(np.array_equal(live, data["live"]), "survivors")
    price = np.where(first == -1, solve, miss)
    loss = optimum - (first == -1).sum(axis=2)
    check(np.all((price >= 0) & (price <= loss[:, :, None])), "row price vs regret")
    status = np.select((solve < 0, solve > 0, miss == 0), (0, 1, 2), 3)
    return {
        "ids": data["ids"],
        "names": data["names"],
        "states": np.array(STATES),
        "status": status.astype(np.int8),
        "depth": depth.astype(np.int8),
        "solve_loss": solve.astype(np.int8),
        "miss_loss": miss.astype(np.int8),
        "first": first,
    }


def compare_arrays(path, out):
    with np.load(path, allow_pickle=False) as archive:
        check(sorted(archive.files) == sorted(out), f"schema {path}")
        for key, expected in out.items():
            got = archive[key]
            check(
                got.dtype == expected.dtype and np.array_equal(got, expected),
                f"archive discrepancy {path} {key}",
            )


def tallies(out, budget):
    # Assemble a status by first-loss contingency table for each policy family.
    stage = out["first"]
    labels = [str(s).partition(":")[0] for s in out["names"]]
    status = out["status"]
    for name in sorted(set(labels)):
        take = stage[np.array(labels) == name]
        table = Counter(episodes=take.size)
        for i, state in enumerate(STATES):
            subset = take[:, status == i]
            table[f"solved_{state}"] = int((subset == -1).sum())
            table[f"missed_{state}"] = int((subset >= 0).sum())
        for j in range(1, 5):
            table[f"lost_at_{j}"] = int((take == j).sum()) if j <= budget else 0
        table["stopped_early"] = int((take == budget + 1).sum())
        yield name, table


def canonical(table):
    return sorted(tuple(sorted((k, str(v)) for k, v in row.items())) for row in table)


def compare_csv(path, expected):
    with path.open(newline="", encoding="utf-8") as source:
        check(canonical(csv.DictReader(source)) == canonical(expected), f"table discrepancy {path}")


def audit(executable, results=ROOT / "results", against=None):
    raw = (results / "audit/provenance/ledger.json").read_bytes()
    check(sha256(raw).hexdigest() == PIN, "archive ledger changed")
    ledger = json.loads(raw)
    check(len(ledger["archives"]) == 76, "panel count")
    totals = Counter()
    classes = []
    summary = []
    combined = defaultdict(Counter)
    fingerprints = {}
    for file, spec in sorted(ledger["archives"].items()):
        cohort, b, arm = Path(file).stem.rsplit("-", 2)
        b = int(b)
        payload = (results / "paths" / file).read_bytes()
        check(sha256(payload).hexdigest() == spec["sha256"], f"input changed {file}")
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        check(data["names"].tolist() == ledger["policies"], f"policies {file}")
        out = reconstruct(executable, data)
        if against:
            compare_arrays(against / "data" / file, out)
        counts = {
            "episodes": out["first"].size,
            "tests": int((data["traces"] >= 0).sum()),
            "certificates": int((out["first"] == -1).sum()),
        }
        check(counts == spec["counts"], f"counts {file}")
        totals.update(counts)
        fingerprints[file] = sha256(
            b"".join(
                out[k].tobytes() for k in ("status", "depth", "solve_loss", "miss_loss", "first")
            )
        ).hexdigest()
        labels = {"cohort": cohort, "budget": b, "arm": arm}
        classes.append(
            dict(
                **labels,
                menus=len(out["ids"]),
                rows=out["status"].size,
                optimum=int(data["q"][:, 0].sum()),
                **{s: int((out["status"] == i).sum()) for i, s in enumerate(STATES)},
            )
        )
        for name, tally in tallies(out, b):
            summary.append(dict(**labels, policy=name, **tally))
            if arm in {"left", "right", "random"}:
                combined[cohort, name].update(tally)
        print(file, counts["episodes"], file=sys.stderr, flush=True)
    check(totals == ledger["totals"], "grand total")
    for (cohort, name), tally in combined.items():
        summary.append(dict(cohort=cohort, budget="both", arm="study", policy=name, **tally))
    if against:
        compare_csv(against / "classification.csv", classes)
        compare_csv(against / "breakdown.csv", summary)
    return dict(
        panel_count=len(classes),
        breakdown_rows=len(summary),
        **totals,
        classifications={
            k: sum(r[k] for r in classes) for k in ("menus", "rows", "optimum", *STATES)
        },
        optics={name: v for (cohort, name), v in combined.items() if cohort == "optics"},
        panel_digests=fingerprints,
        tables_digest=sha256(json.dumps(canonical(classes + summary)).encode()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--against", type=Path, help="directory produced by experiments.coverage")
    args = parser.parse_args()
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        print(json.dumps(audit(compile_solver(tmp), args.results, args.against), indent=2))
