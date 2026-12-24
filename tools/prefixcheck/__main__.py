"""Rebuild every handoff value and verify reports from the archived policy transcripts."""

import argparse
import json
from hashlib import sha256

from . import seedwise
from .inventory import HERE, TARGET, audit
from .projections import require
from .reports import check_policy_rows, check_suffix, compare_contrasts, panels


def evidence(export=False):
    run, spec, names, h, totals = audit(TARGET)
    values = panels(spec, h)
    data = seedwise.encode(names, values)
    record = {
        "archives": len(h),
        "study_seed_rows": 5214,
        "study_seed_sha256": sha256(data).hexdigest(),
        "menus": sum(a.shape[1] for a in h.values()),
        "policy_menus": sum(a.shape[0] * a.shape[1] for a in h.values()),
        "handoff_values": sum(a.size for a in h.values()),
        **totals,
        **check_policy_rows(TARGET, names, values),
        "previous_last_step": check_suffix(names, h),
        **compare_contrasts(TARGET, run, spec, names, values),
    }
    seedwise.verify(TARGET / "seedwise.csv", data, create=export)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", dest="emit", action="store_true", help="emit recomputed JSON")
    parser.add_argument(
        "--export-seedwise",
        action="store_true",
        help="create results/prefix/seedwise.csv if absent",
    )
    args = parser.parse_args()
    result = evidence(args.export_seedwise)
    text = json.dumps(result, indent=2) + "\n"
    if args.emit:
        print(text, end="")
    else:
        require(
            text == (HERE / "checks.json").read_text(encoding="utf8"), "different prefix evidence"
        )
        print(f"Verified {result['handoff_values']:,} values in {result['archives']} archives.")
        print(
            f"{result['contrasts']} contrasts and {result['crossed_intervals']} crossed intervals agree."
        )


if __name__ == "__main__":
    main()
