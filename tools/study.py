"""Reproduce the main ProbeFork study in an isolated results directory.

Examples:
  python -m tools.study main work/study
  python -m tools.study generate work/from-scratch
  python -m tools.study main work/from-scratch
  python -m tools.study --show all work/study

The main stage defaults to the released cohorts and frozen activations.
'generate' independently reruns the original generation order, including
the split-specific exclusion lists, and checks every record before use.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "results"
SPEC = ROOT / "experiments"
STAGES = ("generate", "main", "readers", "text", "all")
PLAN = json.loads((SPEC / "run.json").read_text(encoding="utf-8"))


def names(spec):
    return tuple(json.loads((SPEC / f"{spec}.json").read_text(encoding="utf-8")))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare_archive(a, b, *, catalog):
    """Accept a new gzip stream only after testing all of its typed records.

    In a new zlib environment predecessor byte digests may also differ. The
    independent audit checks that each 'config' value pins exactly those prior
    streams and specifications. All other fields must match the reference.
    """
    with gzip.open(a, "rt", encoding="utf-8") as x, gzip.open(b, "rt", encoding="utf-8") as y:
        rows = 0
        for rows, (i, j) in enumerate(zip(x, y, strict=True), 1):
            left, right = json.loads(i), json.loads(j)
            if catalog:
                left.pop("config")
                right.pop("config")
            if json.dumps(left, sort_keys=True) != json.dumps(right, sort_keys=True):
                raise ValueError(f"generated record differs in {a} at line {rows}")
    if not rows:
        raise ValueError(f"empty archive {a}")
    return dict(rows=rows, generated=digest(a), released=digest(b))


def validate_destination(root):
    root = root.resolve()
    if root == ROOT or root == RELEASE or RELEASE in root.parents:
        raise ValueError("choose a separate output directory, e.g. work/my-study")
    return root


class Study:
    def __init__(self, root: Path, *, show=False):
        self.root = validate_destination(root)
        self.show = show

    def run(self, module, *args):
        argv = [sys.executable, "-B", "-u", "-m", module, *map(str, args)]
        print("$", shlex.join(argv), flush=True)
        if not self.show:
            env = {
                **os.environ,
                **{
                    k: "1"
                    for k in (
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS",
                        "MKL_NUM_THREADS",
                    )
                },
            }
            subprocess.run(argv, cwd=ROOT, check=True, env=env)

    def copy(self, path):
        src, dst = RELEASE / path, self.root / path
        if self.show:
            print("Verify or copy", path)
            return
        if dst.exists():
            if digest(src) != digest(dst):
                raise ValueError(f"input differs from the released bytes at {dst}")
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as f, dst.open("xb") as g:
            while block := f.read(1024 * 1024):
                g.write(block)
        if digest(src) != digest(dst):
            raise ValueError(f"copy failed for {path}")

    def generate(self):
        """Generate separate files first. Do not touch the release archives."""
        root = self.root / "generation"
        data = root / "datasets"

        def paths(keys):
            return [data / f"{k}.jsonl.gz" for k in keys]

        train = names("train")
        for study, prior in (("train", ()), ("test", train), ("replication", (*train, "optics"))):
            self.run(
                "experiments.catalog", SPEC / f"{study}.json", data, "--exclude", *paths(prior)
            )
        self.run("tools.check_data", data, "--save", root / "datasets.json")
        self.run(
            "tools.check_solvers",
            root / "oracles",
            *paths((*names("test"), "repoptics")),
            "--horizons",
            *PLAN["horizons"],
        )
        if self.show:
            return
        receipts = {}
        for item in ("datasets", "oracles"):
            released = RELEASE / item
            for path in sorted(released.glob("*.jsonl.gz")):
                key = f"{item}/{path.name}"
                receipts[key] = compare_archive(root / key, path, catalog=item == "datasets")
        record = json.dumps(receipts, indent=2, sort_keys=True) + "\n"
        target = root / "comparison.json"
        if target.exists():
            if target.read_text(encoding="utf-8") != record:
                raise ValueError("changed generation result")
        else:
            target.write_text(record, encoding="utf-8")
        print("Reconstructed and checked", len(receipts), "archives.")
        # The analysis ledger pins the precise original bytes. Keep the fresh
        # copies for inspection, including where zlib produced a different stream.
        self.inputs()

    def inputs(self):
        for name in ("datasets", "oracles"):
            for path in sorted((RELEASE / name).iterdir()):
                if path.name.endswith((".json", ".jsonl.gz")):
                    self.copy(path.relative_to(RELEASE))

    def main(self):
        root = self.root
        self.inputs()
        data, weights, paths, tables = (
            root / d for d in ("datasets", "weights", "paths", "tables")
        )
        bank = RELEASE / "models/smol-bank.npz"
        shared = [
            "--seeds",
            *PLAN["seeds"],
            "--modes",
            *PLAN["modes"],
            "--horizons",
            *PLAN["horizons"],
        ]
        self.run(
            "experiments.train",
            data / "matched.jsonl.gz",
            weights,
            "--ordinary",
            data / "unconditioned.jsonl.gz",
            "--bank",
            bank,
            *shared,
            "--steps",
            PLAN["steps"],
            "--batch",
            PLAN["batch"],
            "--lr",
            PLAN["lr"],
            "--entropy",
            PLAN["entropy"],
            "--alpha",
            PLAN["alpha"],
        )
        self.run("experiments.audit_runs", data, weights, bank, tables, "--gradients")
        panel = [data / f"{n}.jsonl.gz" for n in names("test")]
        self.run("experiments.evaluate", weights, paths, *panel, *shared)
        ledger = root / "audit/provenance/ledger.json"
        self.run(
            "experiments.provenance",
            "--results",
            root,
            "--replay",
            "--progress",
            root / "progress",
            "--write",
            ledger,
        )
        self.run("experiments.provenance", "--results", root)
        self.run("experiments.stats", paths, tables, "--results", root)

    def reports(self, ref):
        for name, report, out, opt in (
            ("readers", "reports", "tables", ()),
            ("witness", "witness-reports", "witness-tables", ("--witness",)),
        ):
            self.run(
                "experiments.reader",
                ref / "datasets",
                self.root / name,
                "--seeds",
                *PLAN["seeds"],
                *opt,
            )
            self.run("experiments.reader_eval", self.root / name, ref / "paths", self.root / report)
            self.run("experiments.calibration", ref / "paths", self.root / report, self.root / out)

    def text(self, ref):
        text = self.root / "text"
        banks = RELEASE / "models/text"
        files = [banks / f"{b}.npz" for b in ("smol", "qwen", "smol-rich", "qwen-rich")]
        self.run(
            "experiments.text_train", ref / "datasets/matched.jsonl.gz", text / "weights", *files
        )
        self.run("experiments.text_eval", banks, text / "weights", ref / "paths", text)
        self.run(
            "experiments.audit_runs",
            ref / "datasets",
            ref / "weights",
            RELEASE / "models/smol-bank.npz",
            self.root / "tables",
            "--text",
            text / "weights",
            "--gradients",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("output", type=Path)
    p.add_argument("--show", action="store_true", help="print exact commands without executing")
    p.add_argument(
        "--released",
        action="store_true",
        help="base readers/text on the released numerical results",
    )
    a = p.parse_args()
    study = Study(a.output, show=a.show)
    if a.released and a.stage not in ("readers", "text"):
        p.error("--released is for readers or text")
    ref = RELEASE if a.released else study.root
    if not a.show:
        study.root.mkdir(exist_ok=True, parents=True)
    study.run("experiments.native")
    if a.stage == "generate":
        study.generate()
    if a.stage in ("main", "all"):
        study.main()
    if a.stage in ("readers", "text", "all"):
        study.run("experiments.provenance", "--results", ref)
        if a.stage in ("readers", "all"):
            study.reports(ref)
        if a.stage in ("text", "all"):
            study.text(ref)


if __name__ == "__main__":
    main()
