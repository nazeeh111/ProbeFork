"""Fresh Lean build, declaration checks and negative controls for the core formalization."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "formal"
CHECKS = ("Check", "Extended", "CheckWidth", "CheckTolerance", "RowsCheck")
AXIOMS = {"propext", "Quot.sound", "Classical.choice"}
LINE = re.compile(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def names(lines):
    """Enforce order, declaration identity, uniqueness and individual dependency names."""
    expected = [
        line.split()[2]
        for module in CHECKS
        for line in (SOURCE / f"{module}.lean").read_text().splitlines()
        if line.startswith("#print axioms ")
    ]
    require(len(lines) == len(expected) == 200, "missing or extra axiom report")
    seen = set()
    for text, suffix in zip(lines, expected, strict=True):
        match = LINE.fullmatch(text)
        if not match:
            raise ValueError("invalid report line")
        name, deps = match.groups()
        require(name == suffix or name.endswith("." + suffix), "unexpected declaration")
        require(name not in seen, "duplicate dependency report")
        seen.add(name)
        if deps is not None:
            require(set(deps.split(", ")) <= AXIOMS, "unexpected dependency")
    return len(seen)


def verify(lines):
    count = names(lines)
    corrupted = (
        lines[:-1],
        [lines[0], *lines[:-1]],
        [lines[0].replace("propext", "sorryAx"), *lines[1:]],
        ["'false_name' does not depend on any axioms", *lines[1:]],
    )
    for bad in corrupted:
        try:
            names(bad)
        except ValueError:
            continue
        raise ValueError("accepted a corrupted dependency report")
    return count, len(corrupted)


def controls(source, cache):
    env = dict(os.environ, LEAN_PATH=str(cache))
    totals = {}
    for title, total, false_count in (("Negative", 8, 6), ("Counterchecks", 5, 5)):
        test = (HERE / f"{title}.lean.in").read_text()
        run = subprocess.run(
            ["lean", "-j1", "-DwarningAsError=true", "--stdin"],
            input=test,
            text=True,
            cwd=source,
            env=env,
            capture_output=True,
            check=False,
        )
        out = run.stdout + run.stderr
        kinds = {"false": false_count, "mismatch": total - false_count}
        if not (
            run.returncode == 1
            and out.count("error:") == total
            and out.count("Tactic `decide` proved that the proposition") == false_count
            and out.count("is false") == false_count
            and out.lower().count("error: type mismatch")
            + out.count("error: Application type mismatch")
            == total - false_count
        ):
            raise ValueError(f"unexpected result on {title}\n{out}")
        totals[title] = kinds
    return totals


def audit(path=None):
    if path is None:
        (ROOT / "work").mkdir(exist_ok=True)
        path = Path(tempfile.mkdtemp(prefix="leancheck-", dir=ROOT / "work"))
        shutil.copytree(SOURCE, path / "formal")
        subprocess.run(["sh", "formal/check.sh"], cwd=path, check=True)
    source = path.resolve() / "formal"
    cache = source.parent / "work/formal/checked"
    modules = sorted(SOURCE.glob("*.lean"))
    proof_names = {f.stem for f in modules} - set(CHECKS)
    require(len(proof_names) == 135, "module count changed")
    require({x.stem for x in cache.glob("*.olean")} == proof_names, "unexpected module cache")
    inputs = [*modules, SOURCE / "check.sh", SOURCE / "lean-toolchain"]
    for p in inputs:
        require((source / p.name).read_bytes() == p.read_bytes(), f"different source for {p.name}")
    version = subprocess.check_output(["lean", "--version"], cwd=source, text=True)
    require("version 4.36.0," in version, "expected Lean 4.36.0")
    lines = (cache / "axioms.txt").read_text().splitlines()
    declarations, mutations = verify(lines)
    return dict(
        lean="4.36.0",
        compiled=len(proof_names),
        checks=list(CHECKS),
        reports=declarations,
        rejected_reports=mutations,
        rejected_claims=controls(source, cache),
        hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in inputs},
    ), lines


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--compiled", type=Path, help="inspect an existing build directory (skips compilation)"
    )
    p.add_argument("--export", type=Path, help="save receipts in a new directory")
    args = p.parse_args()
    summary, report = audit(args.compiled)
    documents = {
        "declarations.txt": "\n".join(report) + "\n",
        "lean.json": json.dumps(summary, indent=2) + "\n",
    }
    if args.export:
        args.export.mkdir(parents=True)
    for filename, body in documents.items():
        if args.export:
            (args.export / filename).write_text(body)
        else:
            require((HERE / filename).read_text() == body, f"receipt changed {filename}")
    print("Core Lean controls passed. Reports", len(report))
