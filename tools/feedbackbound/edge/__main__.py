"""Check the one-purchase capacity range with one changed column."""

import argparse
import json
from pathlib import Path

from .verify import best, case, verify

RECEIPT = Path(__file__).with_name("verified.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--case",
        type=int,
        nargs=3,
        metavar=("TESTS", "CAP", "NAMES"),
        help="construct one witness and list every action's payoff",
    )
    mode.add_argument(
        "--best",
        type=int,
        nargs=3,
        metavar=("TESTS", "CAP", "NAMES"),
        help="maximize the premium even when below the cap",
    )
    mode.add_argument("--print", action="store_true", help="emit a newly computed receipt")
    parser.add_argument("--both", action="store_true", help="cap both settings in --case or --best")
    args = parser.parse_args()
    if args.case is not None or args.best is not None:
        try:
            fn = case if args.case is not None else best
            result = fn(*(args.case or args.best), both=args.both)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(result, sort_keys=True, indent=2))
        return
    if args.both:
        parser.error("--both requires --case or --best")
    result = verify()
    if args.print:
        print(json.dumps(result, sort_keys=True, indent=2))
        return
    saved = json.loads(RECEIPT.read_text(encoding="utf8"))
    if json.dumps(result, sort_keys=True) != json.dumps(saved, sort_keys=True):
        raise ValueError("one-purchase checks differ from the recorded results")
    n = sum(x["cases"] for x in result["constructions"])
    print(
        f"Verified {n:,} constructions, {result['totals']['ordered']:,} ordered pairs "
        f"and {result['controls']['episodes']} public episodes."
    )


if __name__ == "__main__":
    main()
