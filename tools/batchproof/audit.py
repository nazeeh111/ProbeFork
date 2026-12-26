"""Validate theorem contracts, transitive axioms, and compiler exports."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

from tools.refinement.audit import ALLOWED, entries, inventory, named, require

HERE = Path(__file__).resolve().parent
CONTRACTS = {
    "local_contract", "order_contract", "cap_contract", "width_contract",
    "four_symbols", "planning_contract", "scalar_contract",
}


def audit(folder: Path):
    requests = re.findall(r"^#print axioms (\S+)$", (HERE / "BatchChecks.lean").read_text(),
                          flags=re.MULTILINE)
    text = (folder / "axioms.txt").read_text()
    reports = entries(text, requests)
    require(len(reports) == 80 and text == (HERE / "axioms.txt").read_text(),
            "theorem set or reported dependencies changed")
    prefix = "ProbeFork.Batch."
    require(all(x.startswith(prefix) for x in reports), "unrelated theorem")
    contracts = {prefix+"Accept."+name for name in CONTRACTS}
    require(contracts <= reports.keys(), "missing acceptance contract")
    lines = text.splitlines(keepends=True)
    for damage in ("".join(lines[:-1]), lines[1]+"".join(lines[1:]),
                   text.replace("Quot.sound", "unapproved", 1),
                   text.replace("Batch.Accept.", "Batch.Unchecked.", 1)):
        try:
            entries(damage, requests)
        except ValueError:
            continue
        raise ValueError("accepted corrupt reports")
    with (folder / "batch.ndjson").open() as stream:
        terms, axioms = inventory(stream)
    missing = {named(n) for n in reports} - terms
    require(not missing, f"missing terms {missing}")
    used = {named(a) for deps in reports.values() for a in deps}
    require(axioms == used == {named(a) for a in ALLOWED},
            "exported axiom inventory or expected foundations changed")
    print(f"{len(contracts)} acceptance contracts, {len(reports)} axiom reports and "
          "four report corruption tests passed.")
    print(f"Export contains {len(terms)} theorem declarations. "
          f"Axioms present are {', '.join(sorted(ALLOWED))}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    audit(cli.parse_args().folder)
