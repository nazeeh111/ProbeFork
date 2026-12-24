"""Check the finite identities supporting the asymptotic construction."""

import argparse
import json
from pathlib import Path

from .audit import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oracle", action="store_true", help="also check the tiny instance with ProbeFork"
    )
    parser.add_argument("--check", action="store_true", help="compare to the archived audit record")
    args = parser.parse_args()
    output = audit(args.oracle)
    if args.check:
        path = Path(__file__).with_name("evidence.json")
        stored = json.loads(path.read_text(encoding="utf-8"))
        if not args.oracle:
            for key in ("solved_A", "solved_B"):
                del stored["tiny"][key]
        if output != stored:
            raise ValueError("record changed")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
