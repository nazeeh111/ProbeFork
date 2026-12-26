"""Audit transitive axioms, exported theorem names and synthetic integer cases."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

from probefork.leaf import LeafRule
from tools.refinement.audit import ALLOWED, entries, inventory, named, require

ROOTS = (
    "four_exact", "sufficient_iff", "limit_exact", "unbounded", "cell_bounds",
    "one_name", "classify", "same_scores", "transfer",
)


def audit(folder: Path) -> None:
    roots = ["ProbeFork.Leaf." + name for name in ROOTS]
    reports = entries((folder / "axioms.txt").read_text(), roots)
    with (folder / "leaf.ndjson").open() as stream:
        terms, axioms = inventory(stream)
    require(all(named(name) in terms for name in roots), "missing theorem")
    declared = {named(a) for deps in reports.values() for a in deps}
    require(axioms == declared == {named(x) for x in ALLOWED}, "unexpected axiom inventory")
    print(f"Verified {len(roots)} reports and {len(terms)} exported theorem declarations.")
    print(f"Only {', '.join(sorted(ALLOWED))} occur as axioms.")


def controls() -> None:
    # The sign of an integer numerator is independently computed here as a
    # sum of per-name terms, with each name carrying one or more worlds.
    checked = 0
    for a, b, c in product(range(-5, 6), repeat=3):
        rule = LeafRule.from_weights(a / 2, b / 2, c / 2)
        limit = rule.limit()
        for m in range(1, 17):
            wrong = set()
            for n in range(1, 5):
                for s in range(n, m*n+1):
                    r = s - n
                    sign = a + c*n + (2*b+c)*r > 0
                    require(rule.predicts(s, r) == sign, "sign error")
                    if sign != (n == 1):
                        wrong.add((s, r))
                    checked += 1
            witness = rule.counterexample(m)
            require((limit is None or m <= limit) == (not wrong), "incorrect cap")
            require(witness in wrong if wrong else witness is None, "incorrect witness")
    print(f"Checked {checked:,} synthetic cells against the Python sign, cap and witness.")

    for m in range(2, 17):
        k = m - 1
        mutants = (
            (4*k, 2*k+1, -4*k), (4*k, k-1, -2*k),
            (4*k+3, k, -2*k-1), (2*k+3, k+1, -2*k-1),
        )
        probes = ((1, 0), (m, k), (2, 0), (2*m, 2*k))
        for weights, probe in zip(mutants, probes, strict=True):
            rule = LeafRule(*weights)
            missed = [(s, r) for s, r in probes if rule.predicts(s, r) != (s-r == 1)]
            require(missed == [probe], "expected just the omitted test to fail")
    print("Verified the four isolated errors at each cap from two through sixteen.")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        audit(Path(sys.argv[1]))
    elif len(sys.argv) == 1:
        controls()
    else:
        raise SystemExit("Usage: python -BS -m tools.leafproof.audit [build_directory]")
