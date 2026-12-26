"""Rebuild the focused article and a separate, self-contained submission archive."""

import argparse
from pathlib import Path

from paper import bundle, metadata, references
from . import tables

HERE = Path(__file__).resolve().parent


def build(out, check=False):
    for name, content in (
        ("references.bib", references.build(HERE)),
        ("abstract.txt", metadata.plain((HERE/"abstract.tex").read_text())+"\n"),
    ):
        path = HERE/name
        if check:
            if path.read_text(encoding="utf8") != content:
                raise ValueError("stale "+name)
        else:
            path.write_text(content, encoding="utf8")
    tables.build(check=check)
    bundle.build(out, check=check, directory=HERE, tables=tables, stem="probefork",
                 source_name="probefork-arxiv.tar.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE.parent/"output")
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    build(options.out, options.check)
