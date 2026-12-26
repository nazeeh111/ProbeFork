"""Verify a JSON list of exact reset-ratio optima without running an LP solver."""

import argparse
from pathlib import Path

from . import read


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    try:
        checked = read(args.path)
    except (ValueError, OSError) as error:
        cli.error(str(error))
    print("budget  ratio  ratio / 2^(budget-3)")
    for budget, ratio in sorted(checked.items()):
        print(budget, ratio, ratio / (1 << (budget-3)))


if __name__ == "__main__":
    main()
