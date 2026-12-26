"""Recreate the seven pooling conditions from minimal inputs and audit Python's file-open events.

Invoke as a script. This audit records Python events and cannot ensure OS isolation.
"""

import argparse
import json
import os
import runpy
import shutil
import sys
import sysconfig
from collections import Counter
from hashlib import sha256
from pathlib import Path

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
BASE = ("__init__", "optimizer", "population", "net", "streams")
MODULES = ("__init__", "optimizer", "actor")
FILES = (
    "tools/__init__.py",
    "experiments/binding/PROTOCOL.md",
    "experiments/pooling/PROTOCOL.md",
    "probefork/data/strict.tsv.gz",
    *(f"tools/bindingfit/{name}.py" for name in BASE),
    *(f"tools/poolingfit/{name}.py" for name in MODULES),
)


def isolated(scratch, pilot):
    if "tools" in sys.modules:
        raise ValueError("invoke as a standalone script in a new interpreter")
    scratch = scratch.resolve()
    fixture = scratch / "inputs"
    output = scratch / "refits"
    scratch.mkdir(parents=True, exist_ok=False)
    allowed = {}
    signatures = {}
    for name in FILES:
        dst = fixture / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dst)
        allowed[dst] = name
        signatures[name] = sha256(dst.read_bytes()).hexdigest()
    seen = Counter()
    unexpected = []
    site = {Path(sysconfig.get_path(name)).resolve() for name in ("purelib", "platlib")}

    def track(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        # PyTorch may read the calling script to format a stack trace.
        if path == SCRIPT or path.is_relative_to(output):
            return
        if any(path.is_relative_to(p) for p in site):
            return
        if path in allowed:
            seen[allowed[path]] += 1
        elif path.is_relative_to(ROOT) or path.is_relative_to(scratch):
            if path.is_relative_to(fixture) and path.suffix == ".pyc" and not path.exists():
                return
            unexpected.append(path)
            raise ValueError("unexpected project input", path)

    os.chdir(fixture)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(fixture))
    sys.argv = ["tools.poolingfit.optimizer", str(output)]
    if pilot:
        sys.argv.append("--pilot")
    sys.addaudithook(track)
    runpy.run_module("tools.poolingfit.optimizer", run_name="__main__")
    if unexpected or set(seen) != set(FILES):
        raise ValueError("incorrect replay inputs", unexpected)
    if any(s.split(".")[0] in {"experiments", "probefork"} for s in sys.modules):
        raise ValueError("unexpected project imports")
    count = len(list(output.glob("*.json")))
    if count != (7 if pilot else 168):
        raise ValueError("incomplete optimizer output")
    return {"fits": count, "opens": dict(seen), "inputs": signatures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path, help="fresh directory for copied inputs and digests")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    print(json.dumps(isolated(args.scratch, args.pilot), indent=2, sort_keys=True))
