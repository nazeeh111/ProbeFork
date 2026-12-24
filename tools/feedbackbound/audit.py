"""Check the transitive theorem reports and exported declarations for feedback."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from tools.refinement.audit import ALLOWED, entries, inventory, named, require

HERE = Path(__file__).resolve().parent


def audit(folder: Path) -> None:
    source = (HERE / "FeedbackChecks.lean").read_text()
    expected = re.findall(r"^#print axioms (\S+)$", source, flags=re.MULTILINE)
    text = (folder / "axioms.txt").read_text()
    require(len(expected) == 67, "wrong number of theorems")
    reports = entries(text, expected)
    require(text == (HERE / "axioms.txt").read_text(), "axiom report changed")
    require(all(n.startswith("ProbeFork.Feedback.") for n in reports), "wrong proofs")
    lines = text.splitlines(keepends=True)
    for damaged in (
        "".join(lines[:-1]),
        lines[1] + "".join(lines[1:]),
        text.replace("Quot.sound", "sorryAx", 1),
        text.replace("Feedback.tradeoff", "Feedback.altered", 1),
    ):
        try:
            entries(damaged, expected)
        except ValueError:
            continue
        raise ValueError("accepted damaged axiom reports")
    with (folder / "feedback.ndjson").open() as stream:
        theorems, axioms = inventory(stream)
    missing = {named(s) for s in reports} - theorems
    require(not missing, f"missing proof terms for {missing}")
    used = {named(ax) for report in reports.values() for ax in report}
    require(axioms == used == {named(s) for s in ALLOWED}, "unexpected exported axioms")
    print(f"{len(reports)} axiom reports verified, four damaged copies rejected.")
    print(f"Export includes {len(theorems)} theorems and only {', '.join(sorted(ALLOWED))}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
