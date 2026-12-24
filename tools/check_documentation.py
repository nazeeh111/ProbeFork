"""Check local documentation links, snippets and release title metadata.

With --working, inspect untracked public files as well as tracked ones.
In an extracted distribution use the checksum manifest. Remote URLs are
not fetched. Verifying the literature is a separate review.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import unquote, urlsplit

from tools.evidence import ROOT, MANIFEST, parse

LINK = re.compile(r"!?\[[^\]\n]*\]\((?:<([^>]+)>|([^()\s]+))(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"(?ms)^([~\x60]{3,})([^\n]*)\n(.*?)^\1\s*$")
LOCAL = re.compile(r"/Users/[^/\s]+/|/private/(?:var|tmp)/|/home/[^/\s]+/|[A-Za-z]:\\Users\\")
DOCTYPES = {
    ".md",
    ".tex",
    ".txt",
    ".bib",
    ".yml",
    ".toml",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".cpp",
    ".v",
    ".mjs",
    ".html",
    ".py",
    ".lean",
    ".sh",
    ".cff",
    ".log",
}


def candidates(working):
    if working:
        files = (
            subprocess.check_output(
                ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
            )
            .decode()
            .split("\0")
        )
        return {p for p in files if p and (ROOT / p).is_file()}
    return set(parse((ROOT / MANIFEST).read_text(encoding="utf-8"))) | {MANIFEST}


def headings(path):
    names = set()
    used = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("#"):
            title = line.lstrip("#").strip().lower()
            title = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", title)
            title = re.sub(r"[^\w \-]", "", title).replace(" ", "-")
            count = used.get(title, 0)
            names.add(title if not count else f"{title}-{count}")
            used[title] = count + 1
    return names


def check(working=False):
    files = candidates(working)
    permitted = {ROOT / f for f in files}
    folders = set()
    for target in permitted:
        folders.update(target.parents)
    errors = []
    links = examples = 0
    for key in sorted(files):
        p = ROOT / key
        if p.suffix not in DOCTYPES and p.name not in {"NOTICE", "Makefile"}:
            continue
        s = p.read_text(encoding="utf8")
        if p.name != "check_documentation.py":
            for i, line in enumerate(s.splitlines(), 1):
                if LOCAL.search(line):
                    errors.append(f"{key}:{i} local path")
                    break
        if p.suffix != ".md":
            continue
        for fence in FENCE.finditer(s):
            if fence[2].strip().lower() == "python":
                try:
                    ast.parse(fence[3], key)
                    examples += 1
                except SyntaxError as exc:
                    errors.append(f"{key} Python snippet {exc}")
        for link in LINK.finditer(FENCE.sub("", s)):
            raw = link[1] or link[2]
            url = urlsplit(raw)
            if url.scheme in ("http", "https", "mailto"):
                continue
            if url.scheme or url.netloc or url.path.startswith("/"):
                errors.append(f"{key} nonportable link {raw}")
                continue
            dest = (p.parent / unquote(url.path)).resolve() if url.path else p
            if (dest not in permitted and dest not in folders) or not dest.is_relative_to(ROOT):
                errors.append(f"{key} missing target {raw}")
            elif (
                url.fragment
                and dest.suffix == ".md"
                and unquote(url.fragment) not in headings(dest)
            ):
                errors.append(f"{key} unknown heading {raw}")
            links += 1
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
    cite = (ROOT / "CITATION.cff").read_text(encoding="utf8")
    if f"version: {meta['version']}" not in cite.splitlines():
        errors.append("CITATION.cff version")
    demo = json.loads((ROOT / "results/audit/deployment.json").read_bytes())
    if (
        demo["choice_disagreements"]
        or f"{demo['states']:,}" not in (ROOT / "demo/README.md").read_text()
    ):
        errors.append("demo deployment discrepancy")
    for issue in errors:
        print(issue)
    print(f"Inspected {len(files):,} files, {links} local links and {examples} Python examples.")
    return not errors


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--working", action="store_true")
    raise SystemExit(int(not check(p.parse_args().working)))
