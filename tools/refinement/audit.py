"""Compare Lean's reports with a separate inventory of its exported proof terms."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = {"finite_refinement", "forced_refinement", "squeeze"}
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
REPORT = re.compile(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])")


def require(value, message):
    if not value:
        raise ValueError(message)


def entries(text, expected):
    rows = text.splitlines()
    require(len(rows) == len(expected), "wrong number of dependency records")
    result = {}
    for line, name in zip(rows, expected, strict=True):
        match = REPORT.fullmatch(line)
        require(match and match[1] == name and name not in result, f"wrong dependency row {name}")
        uses = match[2].split(", ") if match[2] else []
        require(len(set(uses)) == len(uses) and set(uses) <= ALLOWED, f"forbidden axiom at {name}")
        result[name] = set(uses)
    return result


def audit_reports(folder):
    text = (folder / "axioms.txt").read_text()
    source = (HERE / "RefineChecks.lean").read_text()
    expected = re.findall(r"^#print axioms (\S+)$", source, flags=re.MULTILINE)
    require(len(expected) == 23, "wrong number of requested checks")
    result = entries(text, expected)
    require(text == (HERE / "axioms.txt").read_text(), "dependency record changed")
    lines = text.splitlines(keepends=True)
    for damaged in (
        "".join(lines[:-1]),
        lines[1] + "".join(lines[1:]),
        text.replace("Quot.sound", "unapproved", 1),
        text.replace("Trace.root", "Trace.unrelated", 1),
    ):
        try:
            entries(damaged, expected)
        except ValueError:
            continue
        raise ValueError("accepted a damaged dependency report")
    return result


def named(path):
    return tuple(path.split("."))


def inventory(stream):
    """Read NDJSON names structurally, without interpreting dots in a component."""
    names = {0: ()}
    axioms = set()
    theorems = set()
    first = json.loads(next(stream))
    require(first["meta"]["lean"]["version"] == "4.36.0", "wrong export version")
    for line in stream:
        row = json.loads(line)
        if "in" in row:
            index = row["in"]
            require(index not in names, "duplicate name identifier")
            node = row.get("str", row.get("num"))
            part = node["str"] if "str" in row else node["i"]
            names[index] = (*names[node["pre"]], part)
        for category, recorded in (("axiom", axioms), ("thm", theorems)):
            if category in row:
                entity = row[category]
                name = names[entity["name"]]
                require(name not in recorded, f"duplicate {category} declaration")
                require(not entity.get("isUnsafe", False), "unsafe declaration")
                recorded.add(name)
    return theorems, axioms


def audit_export(folder, reports):
    with (folder / "refinement.ndjson").open() as stream:
        theorems, axioms = inventory(stream)
    targets = {"ProbeFork.Refinement." + name for name in ROOTS}
    require(all(named(name) in theorems for name in targets), "missing root theorem")
    expected = {named(ax) for root in targets for ax in reports[root]}
    require(axioms == expected == {named(ax) for ax in ALLOWED}, "unexpected exported axiom set")
    print(
        f"Verified {len(reports)} reports and {len(targets)} exported roots. "
        f"The export includes {len(theorems)} theorem declarations. "
        f"Only {', '.join(sorted(ALLOWED))} occur as axioms."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    audit_export(args.folder, audit_reports(args.folder))
