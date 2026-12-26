"""Derive plain ASCII abstract text for the submission form from the manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "abstract.txt"


def plain(source):
    match = re.fullmatch(
        r"\s*\\begin\{abstract\}\s*\\noindent\s*(.*)\\end\{abstract\}\s*", source, re.DOTALL
    )
    if not match:
        raise ValueError("expected a single abstract")
    body = " ".join(match[1].split())
    body = body.replace("\\PF\\ ", "ProbeFork ").replace(r"\%", " percent")
    body = body.replace(r"$k\ge2$", "k >= 2").replace(r"$\max(7,k+4)$", "max(7,k+4)")
    body = body.replace(r"$b\ge3$", "b >= 3").replace(r"$(7/6)2^{b-3}$", "(7/6) 2^(b-3)")
    body = re.sub(r"\$\[([+-]?\d+\.\d+),\s*([+-]?\d+\.\d+)\]\$", r"[\1, \2]", body)
    if not body.isascii() or any(c in body for c in "\\{}$~") or not 0 < len(body) <= 1920:
        raise ValueError("review formatting and length of the submission abstract")
    return body


def build(check=False):
    content = plain((HERE / "abstract.tex").read_text(encoding="utf-8"))
    expected = content + "\n"
    if check:
        if OUTPUT.read_text(encoding="ascii") != expected:
            raise ValueError("stale plain-text abstract")
    else:
        OUTPUT.write_text(expected, encoding="ascii")
    print(f"Submission abstract, {len(content)} characters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    build(parser.parse_args().check)
