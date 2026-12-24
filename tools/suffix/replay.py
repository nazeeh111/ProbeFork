"""Audit the released bounds from the stored scores and independent readouts."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json

import numpy as np

from tools.check_census import RESULTS, check_csv

from . import archives, bounds, control, examples, frontier, handoff, twins
from .model import ensure


def binary64(features, name, inventory):
    """Independent NumPy evaluation of a trained checkpoint, on the same inputs."""
    from safetensors.numpy import load

    family, seed = name.split(":")
    key = f"weights/{family}-{seed}.safetensors"
    payload = (RESULTS / key).read_bytes()
    ensure(hashlib.sha256(payload).hexdigest() == inventory[key], "weight provenance")
    params = {k: v.astype(np.float64) for k, v in load(payload).items()}
    if family == "grid":
        code = params["grid"]
    else:
        # Apply the low-rank update and the learned readout as row-vector maps.
        adapted = (
            params["base"]
            + (params["gate"] @ params["lora_a.weight"].T) @ params["lora_b.weight"].T
        )
        hidden = adapted * params["norm"] / np.sqrt(1e-5 + (adapted**2).mean(1, keepdims=True))
        code = hidden @ params["readout.weight"].T
    code = (code - code.mean(axis=0)) / np.sqrt(code.var(axis=0) + 1e-6)
    index = 16 * features.astype(np.float64)
    block = np.minimum(index.astype(int), 15)
    delta = (index - block)[..., None]
    embedding = (1 - delta) * code[block] + delta * code[block + 1]
    pre = (
        embedding.reshape(len(features), -1) @ params["scorer.0.weight"].T + params["scorer.0.bias"]
    )
    pred = (pre / (1 + np.exp(-pre))) @ params["scorer.2.weight"].T + params["scorer.2.bias"]
    return pred.ravel()


def compare(folder, high_precision=False):
    """Rebuild the complete sixteen-row tables and their supporting logits."""
    cases = list(bounds.catalog())
    with (folder / "limits.csv").open(encoding="utf8") as f:
        released = [x for x in csv.DictReader(f) if x["n"] == "16"]
    with gzip.open(folder / "extrema.csv.gz", "rt", encoding="utf8") as f:
        extrema = [x for x in csv.DictReader(f) if x["n"] == "16"]
    with (folder / "scores.csv").open(encoding="utf8") as f:
        hashes = {int(row["m"]): row for row in csv.DictReader(f) if row["n"] == "16"}
    inventory = json.loads((RESULTS / "audit/provenance/ledger.json").read_text())["inputs"]
    expected_counts, expected_detail, report = [], [], {}
    for m in range(5, 9):
        subset = bounds.select(cases, 16, m)
        bank, index = bounds.matrices(subset, 16, m)
        with np.load(folder / f"width{m}.npz", allow_pickle=False) as src:
            ensure(
                np.array_equal(bank, src["bank"]) and tuple(src["labels"]) == bounds.MODELS,
                "changed numerical input",
            )
            scores = src["logits"]
        for field, raw in (("bank", bank), ("scores", scores)):
            ensure(
                hashlib.sha256(raw.astype("<f4").tobytes()).hexdigest() == hashes[m][field],
                f"changed {field}",
            )
        base = bounds.gaps(index, scores)
        for head, detail, counts in bounds.rows(16, m, subset, base):
            expected_counts.append({**head, **counts})
            expected_detail.extend(detail)
        entry = {"vectors": len(bank), "menus": len(subset)}
        if high_precision:
            alternative = scores.astype(np.float64)
            for i, name in enumerate(bounds.MODELS):
                if bounds.TRAINED[i]:
                    alternative[i] = binary64(bank, name, inventory)
            err = float(np.abs(alternative - scores).max())
            changed = (bounds.gaps(index, alternative) > 0) != (base > 0)
            entry.update(max_logit_error=err, changed_eligibility=int(changed.sum()))
            ensure(err < 0.001, "unexpected score discrepancy")
            ensure(not changed.any(), "strict pass condition changed in binary64")
        report[m] = entry

    for saved, expected in ((released, expected_counts), (extrema, expected_detail)):
        exact = [{k: str(v) for k, v in row.items()} for row in expected]
        ensure(saved == exact, "changed sixteen-row comparison")
    return report


def verify(folder, weights=False, numerical=False, verilog=False):
    def verify_json(stem, output):
        expected = json.loads((folder / (stem + ".json")).read_text())
        ensure(json.loads(json.dumps(output)) == expected, f"changed {stem} evidence")

    verify_json("apparatus", examples.examples(verilog=verilog, source=folder))
    before = json.loads((folder / "control.json").read_text())
    ensure(control.minimum() == before["minimum"], "single-coordinate obstruction changed")
    report = {"sixteen_rows": compare(folder, numerical or weights)}
    examples_scored = {
        **handoff.challenge_scores(folder, replay=weights),
        **handoff.dormant(folder),
    }
    verify_json("handoff-summary", examples_scored)
    report.update(examples_scored)
    if numerical or weights:
        inventory = json.loads((RESULTS / "audit/provenance/ledger.json").read_text())["inputs"]
        with np.load(folder / "handoff.npz", allow_pickle=False) as stored:
            x, y = stored["bank"], stored["logits"]
        err = max(
            float(np.abs(binary64(x, name, inventory) - y[i]).max())
            for i, name in enumerate(bounds.MODELS)
            if bounds.TRAINED[i]
        )
        ensure(2 * err < report["min_forced_clearance"], "paired handoff is not stable")
        report["max_handoff_error"] = err
    raw = list(archives.archive_records())
    check_csv(folder / "traces.csv", raw)
    check_csv(folder / "trace_totals.csv", list(archives.summarize(raw)))
    report["archived_trajectories"] = sum(r["trials"] for r in raw)
    repair = frontier.summarize(folder, portable=weights)
    report["primary"] = {
        key: repair[key]["after"] if key.startswith("keep") else repair[key]
        for key in ["trials", "before", "after", "keep_ids", "keep_all"]
    }
    witness = twins.audit(folder, weights=weights, double=numerical, verilog=verilog)
    report["matched_direct"] = {
        name: [x["direct_example"][side + "_direct"] for side in ("left", "right")]
        for name, x in witness.items()
    }
    if weights:
        from .crosscheck import audit

        report["reduction"] = audit()
        verify_json("reduction", report["reduction"])
        check = control.audit()
        ensure(
            check["minor"] == before["minor"] and check["bank_sha256"] == before["bank_sha256"],
            "changed prefix",
        )
        ensure(check["candidate_splits"] == before["candidate_splits"], "control size changed")
        methods = [name for name in check if name.startswith(("grid", "smol"))]
        ensure(check.keys() == before.keys(), "incomplete control metadata")
        for tag in methods:
            ensure(before[tag]["min_score_gap"] > 0, "nonpositive recorded margin")
            for key, value in check[tag].items():
                ensure(abs(before[tag][key] - value) < 1e-4, "control sensitivity failure")
        report["control"] = {k: check[k]["min_score_gap"] for k in methods}
        bounds.run(folder, False)
    return report


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=bounds.EVIDENCE)
    parser.add_argument("--weights", action="store_true", help="re-score the complete sweep")
    parser.add_argument(
        "--double", action="store_true", help="also evaluate trained weights in NumPy"
    )
    parser.add_argument("--verilog", action="store_true", help="also invoke Icarus Verilog")
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.weights, args.double, args.verilog), indent=2))


if __name__ == "__main__":
    main()
