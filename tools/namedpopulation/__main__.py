"""Verify the named support population and optionally reconstruct it from the census."""

import argparse
from collections import Counter
from hashlib import sha256

from .catalog import RECORDS, TABLE, baseline, check, population_text, recollect, reduce_pairs
from .verify import audit, parse_population, parse_records


def report(records, entries, data):
    by_n = Counter()
    orbits = Counter()
    for row in entries:
        by_n[row.n] += row.weight
        orbits[row.n] += 1
    print("N orbits ordered_support_pairs")
    for n in sorted(by_n):
        print(n, orbits[n], by_n[n])
    print(len(records), "normalized records,", len(entries), "orbits,", by_n.total(), "pairs")
    print("SHA-256", sha256(data).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--orbits", action="store_true", help="regenerate all orbit representatives with C++17"
    )
    parser.add_argument("--rebuild", action="store_true", help="also rerun the six-test census")
    args = parser.parse_args()
    coverage, spectrum = baseline()
    raw = RECORDS.read_bytes().decode("ascii")
    data = TABLE.read_bytes()
    records = parse_records(raw)
    entries = parse_population(data.decode("ascii"))
    pairs = audit(records, entries, coverage, spectrum)
    if args.rebuild:
        check(recollect(coverage) == raw, "normalized records changed")
    if args.orbits or args.rebuild:
        rebuilt = population_text(reduce_pairs(pairs)).encode("ascii")
        check(rebuilt == data, "population changed")
    report(records, entries, data)


if __name__ == "__main__":
    main()
