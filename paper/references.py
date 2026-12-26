"""Build one minimal, reproducible BibTeX database from the source audit and manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

PAPER = Path(__file__).resolve().parent
AUDIT = PAPER.parent / "docs" / "research"
SOURCES = [
    PAPER / "sources.bib",
    *(AUDIT / f"{n}.bib" for n in ("related", "theory", "benchmarks", "optics")),
]
CITE = re.compile(r"\\cite[pt]?\*?(?:\[[^]]*\]){0,2}\{([^}]+)\}")
ENTRY = re.compile(r"(?ms)^@\w+\{([^,\s]+),.*?^\}")


def build(directory=PAPER):
    keys = set()
    for source in sorted(directory.glob("*.tex")):
        for group in CITE.findall(source.read_text(encoding="utf8")):
            keys.update(k.strip() for k in group.split(","))
    db = {}
    for source in SOURCES:
        for match in ENTRY.finditer(source.read_text(encoding="utf8")):
            key = match.group(1)
            item = match.group().strip()
            # The longer research bibliography overlaps the initial benchmark scan.
            db.setdefault(key, item)
    missing = keys.difference(db)
    if missing:
        raise ValueError(f"missing sources {sorted(missing)}")
    return "\n\n".join(db[k] for k in sorted(keys)) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = build()
    dest = PAPER / "references.bib"
    if args.check:
        if text != dest.read_text(encoding="utf8"):
            raise SystemExit("regenerate references.bib")
    else:
        dest.write_text(text, encoding="utf8")
    print(f"{len(ENTRY.findall(text))} sources cited")


if __name__ == "__main__":
    main()
