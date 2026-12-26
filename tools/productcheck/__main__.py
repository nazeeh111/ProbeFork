"""Rebuild finite certificates for aggregate reports and local clarification."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import conflict, named, paired, product, rectangle


def public():
    """Compare one three-setting conflict with the released estimator."""
    from probefork import BatchDecoder, BatchMargins, Oracle, Table

    b, selectors, support = conflict.instrument(3, 1, 4, simple=True)
    public = []
    fields = []
    q = []
    for option in range(1, len(selectors)):
        rows = support(1 | (1 << option))
        table = Table(len(rows), product.columns(4 + 2 + b, rows))
        report, extra = BatchMargins.collect(table, 3, resolution=1)
        decoder = BatchDecoder(report)
        exact = Oracle(table)
        policy = decoder.policy(extra)
        current = tuple(policy.q().values())
        named.require(current == exact.q(3), "released values")
        named.require(policy.value() == exact.value(3), "released optimum")
        public.append(report)
        fields.append(extra)
        q.append(current)
    named.require(len(set(public)) == len(set(q)) == 1, "public equality")
    named.require(len(set(fields)) == 3, "unresolved conflict")
    print("Three response tables agree with the packaged planner.")


def quick():
    """A small subset of each design with no environment import."""
    root = Path(__file__).parent
    rows = (
        ("named", named.run(3, 0, 3, 3)),
        ("rectangle", rectangle.run(3, 2, 2)),
        ("conflict", conflict.run(3, 1, 4, True)),
        ("product", product.scan(3, 0, 2, 1, "one")),
    )
    for name, row in rows:
        data = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
        named.require(
            row in (data if isinstance(data, list) else data["examples"]), "different control", name
        )
    print("Small examples in four checker families agree.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="recompute every recorded entry")
    parser.add_argument("--public", action="store_true", help="also run the packaged planner")
    args = parser.parse_args()
    if args.all:
        for module in (rectangle, named, conflict, product, paired):
            subprocess.run([sys.executable, "-BS", "-m", module.__name__, "--check"], check=True)
    else:
        quick()
    if args.public:
        public()


if __name__ == "__main__":
    main()
