"""Check the fixture in Icarus Verilog and enumerate all common policies in C++17."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

from . import digest, require
from .circuits import identity
from .feedback import compute, cross_check
from .synthesis import search as find_tap
from .verilog import netlist

HERE = Path(__file__).resolve().parent


def command(name):
    found = shutil.which(name)
    require(found is not None, "missing command", name)
    return str(Path(found).absolute())


def verify(folder):
    compiler, runtime, cpp = map(command, ("iverilog", "vvp", "c++"))
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    source = netlist()
    require(source == (HERE / "witness.sv").read_text(encoding="ascii"), "fixture drift")
    (folder / "witness.sv").write_text(source, encoding="ascii")
    shutil.copyfile(HERE / "feedback_check.cpp", folder / "feedback_check.cpp")
    search = Path(compiler).parent.parent / "lib" / "ivl"
    build = [compiler]
    # Some relocatable packages invoke Icarus helpers using unquoted paths.
    if " " in str(search) and (search / "ivl").is_file():
        relative = os.path.relpath(search, folder)
        if " " in relative:
            (folder / "ivl").symlink_to(search, target_is_directory=True)
            relative = "ivl"
        build.append("-B"+relative)

    def run(args, data=None):
        env = dict(os.environ, TMPDIR=".", CLANG_MODULE_CACHE_PATH=str(folder/"modules"))
        done = subprocess.run(args, cwd=folder, env=env, check=True, input=data,
                              stdout=subprocess.PIPE, timeout=120)
        return done.stdout

    run([*build, "-g2012", "-Wall", "-s", "verify", "-o", "gates", "witness.sv"])
    raw = run([runtime, "gates"])
    (folder / "columns.txt").write_bytes(raw)

    def decode(text):
        lines = text.splitlines()
        require(b"All nine probes matched" in lines[9], "hardware replay incomplete")
        return [list(map(int, x.split())) for x in lines[:9]]

    observations = decode(raw)
    require(observations == decode((HERE / "witness-vvp.txt").read_bytes()), "changed columns")
    run([cpp, "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
         "feedback_check.cpp", "-o", "enumerate"])
    values = run(["./enumerate"], raw)
    out = folder / "counts.tsv"
    out.write_bytes(values)
    report = compute()
    require(report == json.loads((HERE / "feedback.json").read_bytes()), "changed recurrence")
    cross_check(report, out)
    cross_check(report, HERE / "feedback.tsv")

    for name in ("sweep.sv", "gate_check.cpp"):
        shutil.copyfile(HERE / name, folder / name)
    run([*build, "-g2012", "-Wall", "-s", "sweep", "-o", "sweep", "witness.sv", "sweep.sv"])
    wires = run([runtime, "sweep"])
    (folder / "signals.txt").write_bytes(wires)
    proof, masks = find_tap()
    require(proof == json.loads((HERE / "synthesis.json").read_bytes()), "readout search")
    expected = [[v, i, sum(((c >> i) & 1) << j for j, c in enumerate(columns))]
                for v, columns in enumerate(masks) for i in range(16)]

    def wire_rows(stream):
        return [[int(v), int(i), int(w, 16)] for v, i, w in
                (row.split() for row in stream.splitlines())]

    archive = gzip.decompress((HERE / "signals.txt.gz").read_bytes())
    require(wire_rows(wires) == expected == wire_rows(archive), "original wire census")
    run([cpp, "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
         "gate_check.cpp", "-o", "gate_check"])
    counts = run(["./gate_check"], wires)
    (folder / "gate-counts.tsv").write_bytes(counts)
    indexed = [[int(x) for x in row.split()] for row in counts.splitlines()]
    require(indexed == [[r["vector"], r.get("masks", 0)] for r in proof["proof"]],
            "possible readout counts")
    require((HERE / "gate-counts.tsv").read_bytes() == counts, "readout summary")
    return {
        "source_sweep_sha256": digest(folder / "sweep.sv"),
        "source_gate_check_sha256": digest(folder / "gate_check.cpp"),
        "wire_rows": len(expected), "wire_rows_sha256": identity(expected),
        "gate_counts_sha256": digest(folder / "gate-counts.tsv"),
        "netlist_sha256": digest(folder / "witness.sv"),
        "enumerator_sha256": digest(folder / "feedback_check.cpp"),
        "test_rows_sha256": identity(observations),
        "counts_sha256": digest(out),
        "mandatory_trees": report["mandatory_trees"],
        "optional_trees": report["optional_trees"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new directory for compiler outputs and records")
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    result = verify(args.folder)
    if not args.emit:
        expected = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(result == expected, "native verification receipt")
    print(json.dumps(result, sort_keys=True, indent=2))
