"""Reconstruct every released population, terminal report and acquisition tree."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.unknowncheck.inputs import canonical, digest, require, unique

from .designs import HERE, STUDY, cohort, exclusions, plan, verify_receipt
from .evidence import check
from .models import build, frozen


def validate(root):
    specs = plan()
    systems, signatures, files = exclusions()
    out = {
        "previous_files": len(files),
        "previous_catalogs": digest(files),
        "previous_systems": len(systems),
        "previous_signatures": len(signatures),
        "cohorts": {},
    }
    receipt = json.loads((root / "data/receipt.json").read_bytes(), object_pairs_hook=unique)
    verify_receipt(receipt, specs, files)
    out["source_receipt"] = digest(receipt)
    native, models = build(), frozen()
    for index, (key, spec) in enumerate(specs.items()):
        records, data = cohort(root, key, spec, receipt["generated"][key], systems, signatures)
        reports = check(root, key, index, records, native, models)
        out["cohorts"][key] = dict(**data, **reports)
        print(f"Verified {key} with {len(records)} systems.", file=sys.stderr, flush=True)
    return out


def compare(result):
    saved = json.loads((HERE / "evidence.json").read_bytes(), object_pairs_hook=unique)
    # BLAS implementations may differ slightly in float64. The absolute bound,
    # report equality, model hashes and file digests always apply.
    for key, obj in result["cohorts"].items():
        x = saved["cohorts"][key]
        require(
            abs(x["max_abs_logit_error"] - obj["max_abs_logit_error"]) < 1e-10,
            "raw error changed",
            key,
        )
        x["max_abs_logit_error"] = obj["max_abs_logit_error"]
    require(canonical(result) == canonical(saved), "receipt mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STUDY)
    parser.add_argument("--print", action="store_true", help="emit a fresh receipt on stdout")
    args = parser.parse_args()
    result = validate(args.root)
    if args.print:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        compare(result)
        print("All physical readings, exclusions, actions and reports verified.")


if __name__ == "__main__":
    main()
