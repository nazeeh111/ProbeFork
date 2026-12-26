"""Check the selected seven-test pairs and optional full reruns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import HERE, ROOT, check
from .audit import run
from .roles import run as shortcuts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws", action="store_true", help="regenerate all 40 million proposals")
    p.add_argument("--devices", action="store_true", help="simulate optical fields and Verilog")
    p.add_argument("--planner", action="store_true", help="cross-check the package planner")
    p.add_argument("--all", action="store_true", help="do all three optional checks")
    p.add_argument("--scratch", type=Path, default=ROOT / "work/sevenaudit")
    args = p.parse_args()
    expected = json.loads((HERE / "evidence.json").read_text(encoding="utf8"))
    ledger, measured = run()
    check(ledger == (HERE / "openings.tsv").read_bytes(), "per-arm score or cost mismatch")
    role_report = shortcuts(ledger)
    check(role_report == json.loads((HERE / "roles.json").read_text(encoding="utf8")),
          "structural shortcut comparison")
    check(expected.keys() == measured.keys() | {"draws", "devices", "planner"},
          "missing or spurious fields")
    for key, observed in measured.items():
        check(observed == expected[key], "finite evidence mismatch", key)
    print(f"{measured['distinct_arms']} instruments, {measured['batch_comparisons']} batch "
          f"comparisons and {measured['forced_values']} forced openings verified.", flush=True)
    if args.all or args.planner:
        from .planner import compare
        check(compare(ledger) == expected["planner"], "planner verification")
        print("Optional-stop planner and no-replacement control agree.", flush=True)
    if args.all or args.draws:
        from .draws import run as regenerate
        check(regenerate(args.scratch) == expected["draws"], "draw verification")
        print("Full candidate stream and admission decisions reproduced.", flush=True)
    if args.all or args.devices:
        from .devices import run as execute
        check(execute(args.scratch) == expected["devices"], "device verification")
        print("All public gate and diffraction presentations reproduced.")


if __name__ == "__main__":
    main()
