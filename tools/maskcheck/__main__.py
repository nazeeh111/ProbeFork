"""Verify raw, split-mask, count and known-setting results at the first unmatched budget."""

import argparse
import json
import sys
from pathlib import Path

from . import direct, require, tags

SECTIONS = ("controls", "finite", "tags", "mixture", "aliases", "package")


def run(section, computed):
    if section == "controls":
        return direct.controls()
    if section == "finite":
        return direct.finite()
    if section == "tags":
        return {f: tags.check(f) for f in ("routing", "balance")}
    if section == "mixture":
        from .mixture import verify

        return verify()
    if section == "aliases":
        from .aliases import verify

        return verify()
    # Rebuild independent totals before importing the package for comparison.
    from .aliases import verify

    finite = computed.get("finite") or direct.finite()
    aliases = computed.get("aliases") or verify()
    from .package import compare

    return compare(finite, aliases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", choices=SECTIONS)
    parser.add_argument("--print", action="store_true", help="emit results instead of comparing")
    args = parser.parse_args()
    result = {}
    for section in args.only or SECTIONS:
        print(f"Computing {section}", file=sys.stderr, flush=True)
        result[section] = run(section, result)
    if args.print:
        print(json.dumps(result, sort_keys=True, indent=2))
        return
    record = json.loads(Path(__file__).with_name("verified.json").read_text(encoding="utf-8"))
    if not args.only:
        require(set(record) == set(result), "incomplete or unexpected sections")
    for section, data in result.items():
        require(data == record[section], f"results differ in {section}")
    print(f"Matched tools/maskcheck/verified.json for {', '.join(result)}")


if __name__ == "__main__":
    main()
