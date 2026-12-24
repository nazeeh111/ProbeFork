"""Exact finite checks of the final informative purchase.

Run with --write DIR to create a fresh archive. With no output argument
the archived tables and the sixteen-row logits are checked in place.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np

from tools.check_census import FAMILIES, POLICIES, RESULTS, exact_logits

from .control import priority
from .model import anchored, decisive, ensure, vector, weighted

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
MODELS = POLICIES[2:]
TRAINED = np.asarray([not x.startswith("smol_init:") for x in MODELS])
LIMITED = np.asarray([x.startswith("smol_summary:") for x in MODELS])


@dataclass(frozen=True)
class Menu:
    """A representative and its distinct pairs of immediate gain and feature."""

    kind: str
    r: int
    words: tuple
    choices: tuple

    @property
    def size(self):
        return len(self.words)

    @property
    def witness(self):
        return ".".join(map(str, self.words))


def distinct(r, s):
    for words in anchored(r, s):
        if all(any(w >> j & 1 for w in words) for j in range(r)):
            yield words


def catalog():
    # r counts splitting columns, including repeated cuts. The remaining
    # unused columns may all be constant on this particular survivor set.
    for r in range(2, 6):
        for s in range(4, 18):
            if r >= 3:
                for words, choices in decisive(distinct(r, s)):
                    yield Menu("distinct", r, words, choices)
            if s <= 16:
                for words, choices in decisive(weighted(r, s, 3)):
                    yield Menu("triples", r, words, choices)
            if s <= 6:
                for k in range(4, s):
                    for words, choices in decisive(weighted(r, s, k)):
                        yield Menu("other", r, words, choices)


def select(cases, n, m):
    d = min(m - 2, 5)
    return [
        row for row in cases if row.size <= n and row.r <= d and (n == 16 or row.kind == "distinct")
    ]


def matrices(cases, n, m):
    """Build the feature cache and gain comparisons once per shape."""
    # In every alternative action the same unit of merit is one certified row.
    # Check strict ordering of the analytic control on all unequal-gain pairs.
    keys = sorted({key for row in cases for _, key in row.choices})
    for row in cases:
        pairs = [(v, priority(n, a[0], a[1], b[1])) for v, (a, b) in row.choices]
        for v, z in pairs:
            for w, y in pairs:
                if v > w:
                    ensure(n * (z - y) >= 1, "analytic order failure")
    lookup = {(flag, key): vector(n, m, key, flag) for flag in (0, 1) for key in keys}
    order = sorted(set(lookup.values()))
    identity = {val: i for i, val in enumerate(order)}
    indices = np.full((2, len(cases), 2, 5), -1, np.int32)
    for i, row in enumerate(cases):
        best = max(v for v, _ in row.choices)
        for j, (value, key) in enumerate(row.choices):
            for flag in (0, 1):
                indices[flag, i, int(value != best), j] = identity[lookup[flag, key]]
    features = np.frombuffer(b"".join(order), dtype="<f4").reshape(-1, 34).copy()
    return features, indices


def scores(features, root=RESULTS):
    import torch

    files = json.loads((root / "audit/provenance/ledger.json").read_text())["inputs"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x = torch.from_numpy(features)
    data = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        for name in MODELS:
            method, seed = name.split(":")
            data.append(exact_logits(x, method, int(seed), root, files).numpy())
    output = np.stack(data)
    ensure(output.shape == (72, len(features)) and np.isfinite(output).all(), "incomplete logits")
    return output


def gaps(index, logits):
    """Best count-optimal logit minus best strictly inferior logit."""
    out = []
    for vector_scores, limited in zip(logits, LIMITED, strict=True):
        z = np.append(vector_scores, -np.inf)[index[int(limited)]].max(2)
        out.append(z[:, 0] - z[:, 1])
    values = np.stack(out)
    ensure(np.isfinite(values).all(), "every record needs a genuine choice")
    return values


def rows(n, m, cases, gap):
    sizes = np.asarray([row.size for row in cases])
    active = np.asarray([row.r for row in cases])
    classes = np.asarray([row.kind for row in cases])
    families = {"distinct": classes == "distinct"}
    if n == 16:
        families["triples"] = classes == "triples"
        families["repeat_le6"] = (classes != "distinct") & (sizes <= 6)
    for kind, population in families.items():
        for d in range(3 if kind == "distinct" else 2, min(m - 2, 5) + 1):
            for prefix in ("arbitrary", "splitting"):
                cap = n - (0 if prefix == "arbitrary" else m - d)
                take = np.flatnonzero(population & (active <= d) & (sizes <= cap))
                head = {"kind": kind, "n": n, "m": m, "remaining_columns": d, "prefix": prefix}
                if not len(take):
                    yield (
                        head,
                        [],
                        dict(
                            decisive=0,
                            trained="",
                            initial="",
                            **{name: "" for name in FAMILIES},
                            min_abs_boundary="",
                        ),
                    )
                    continue
                # A minimum over every retained decision signature, never an
                # average over representatives. Multiplicity is irrelevant.
                subset = gap[:, take]
                minima = subset.min(1)
                safe = minima > 0
                summary = {
                    "decisive": len(take),
                    "trained": int(safe[TRAINED].sum()),
                    "initial": int(safe[~TRAINED].sum()),
                }
                summary.update(
                    {
                        name: sum(
                            int(ok)
                            for who, ok in zip(MODELS, safe, strict=True)
                            if who.startswith(name + ":")
                        )
                        for name in FAMILIES
                    }
                )
                summary["min_abs_boundary"] = float(np.abs(minima).min())
                detail = []
                for label, line in zip(MODELS, subset, strict=True):
                    wi = int(line.argmin())
                    worst = cases[take[wi]].witness
                    wrong = np.flatnonzero(line <= 0)
                    first, count, margin = "", "", ""
                    if len(wrong):
                        count = int(sizes[take[wrong]].min())
                        firsts = wrong[sizes[take[wrong]] == count]
                        first_i = firsts[line[firsts].argmin()]
                        first = cases[take[first_i]].witness
                        margin = float(line[first_i])
                    detail.append(
                        {
                            **head,
                            "policy": label,
                            "min_gap": float(line[wi]),
                            "worst": worst,
                            "first_size": count,
                            "first": first,
                            "first_gap": margin,
                        }
                    )
                yield head, detail, summary


def table(records, file, output):
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    data = text.getvalue().encode()
    compressed = file.suffix == ".gz"
    if output:
        with file.open("xb") as stream:
            stream.write(gzip.compress(data, mtime=0) if compressed else data)
    else:
        expected = gzip.decompress(file.read_bytes()) if compressed else file.read_bytes()
        ensure(expected == data, f"changed table {file.name}")


def run(folder, output):
    menus = list(catalog())
    summary, details, receipts = [], [], []
    for n in (16, *(i for i in range(8, 25) if i != 16)):
        for m in range(5, 9):
            cases = select(menus, n, m)
            bank, index = matrices(cases, n, m)
            values = scores(bank)
            if n == 16:
                file = folder / f"width{m}.npz"
                if output:
                    with file.open("xb") as stream:
                        np.savez_compressed(stream, bank=bank, logits=values, labels=MODELS)
                else:
                    with np.load(file, allow_pickle=False) as data:
                        ensure(
                            np.array_equal(data["bank"], bank)
                            and np.array_equal(data["logits"], values)
                            and tuple(data["labels"].tolist()) == MODELS,
                            "changed feature cache",
                        )
            receipts.append(
                {
                    "n": n,
                    "m": m,
                    "features": len(bank),
                    "bank": hashlib.sha256(bank.tobytes()).hexdigest(),
                    "scores": hashlib.sha256(values.astype("<f4").tobytes()).hexdigest(),
                }
            )
            for key, detail, totals in rows(n, m, cases, gaps(index, values)):
                summary.append({**key, **totals})
                details.extend(detail)
        print(
            n, "rows checked", len(details), "individual comparisons", file=sys.stderr, flush=True
        )
    table(summary, folder / "limits.csv", output)
    table(details, folder / "extrema.csv.gz", output)
    table(receipts, folder / "scores.csv", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="write a new archive instead of verifying")
    options = parser.parse_args()
    if options.write:
        options.write.mkdir(parents=True, exist_ok=True)
    run(options.write or EVIDENCE, bool(options.write))


if __name__ == "__main__":
    main()
