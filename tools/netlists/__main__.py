"""Offline reproduction for the held-out circuits and model-omission study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .devices import SCRATCH, device
from .systems import RESULTS, cases, panel


def export_one(folder, identifier):
    for row in cases(folder):
        if row["id"] == identifier:
            return panel(row, device(row["design"])).as_dict()
    raise ValueError("unknown case identifier")


def main():
    p = argparse.ArgumentParser(
        prog="python -m tools.netlists",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Start with example or export. Use hashes to verify evidence bytes.
Run check to replay the evidence without HDL tools or PyTorch.
See tools/netlists/README.md for regeneration commands in dependency order.""",
    )
    p.add_argument(
        "task",
        choices=(
            "export",
            "example",
            "hashes",
            "compare",
            "check",
            "pilot",
            "generate",
            "simulate",
            "equations",
            "reference",
            "defer",
            "risk",
            "instruments",
            "shift",
            "coverage",
            "guard",
            "score",
            "layout",
            "tables",
            "readout",
            "sweep",
            "expanded",
        ),
    )
    p.add_argument(
        "--folder",
        type=Path,
        help="data directory. Generate defaults to work/netlists/fresh, other tasks use the archived evidence.",
    )
    p.add_argument("--id", default="add8u_0FP-parity-000", help="system identifier for export")
    args = p.parse_args()
    task = args.task
    folder = args.folder or RESULTS
    if task == "export":
        print(json.dumps(export_one(folder, args.id), indent=2))
    elif task == "example":
        from .example import illustrate

        print(json.dumps(illustrate(folder), indent=2))
    elif task == "compare":
        from .verify import compare

        compare(folder)
    elif task == "check":
        from .verify import check

        check(folder)
    elif task == "hashes":
        from .verify import check_inventory

        check_inventory(folder)
    elif task == "pilot":
        from .pilot import run

        run(folder)
    elif task == "generate":
        from .systems import generate

        generate(args.folder or SCRATCH / "fresh")
    elif task == "simulate":
        from .icarus import run

        run(folder, execute=True)
    elif task == "readout":
        from .readout import run

        run(folder, execute=True)
    elif task == "sweep":
        from .sweep import run

        run(folder, execute=True)
    elif task == "expanded":
        from .expanded import run

        run(folder)
    elif task == "equations":
        from .equations import run

        run(folder, execute=True)
    elif task == "reference":
        from .certify import compute

        compute(folder)
    elif task == "risk":
        from .risk import run

        run(folder)
    elif task == "instruments":
        from .instruments import run

        run(folder, execute=True)
    elif task == "shift":
        from .shift import run

        run(folder)
    elif task == "coverage":
        from .coverage import run

        run(folder)
    elif task == "guard":
        from .guard import run

        run(folder)
    elif task == "defer":
        from .defer import run

        run(folder)
    elif task in {"score", "layout"}:
        from .evaluate import run

        run(folder, layout=task == "layout")
    else:
        from .tables import summarize

        summarize(folder)


if __name__ == "__main__":
    main()
