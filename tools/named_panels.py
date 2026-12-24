"""Reproduce the six-test sampler and check every physical realization."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from gzip import compress, decompress
from hashlib import sha256
from pathlib import Path

from probefork import Table
from probefork.profiles import _named_records
from probefork.realize import (
    _control,
    aperture,
    circuit,
    construction,
    grating,
    realize,
)
from tools.optical_replay import replay as optics
from tools.profile_panels import parts, require
from tools.verilog_replay import replay as verilog

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/namedsix/population.tsv"
HASH = "70cbd7ad77b80924a95cc5dfca8415ed1e6872525bf98628b93e211a0a45b4c0"


def records():
    require(sha256(SOURCE.read_bytes()).hexdigest() == HASH, "population changed")
    with SOURCE.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            n = int(row["n"])
            cols = tuple(map(int, row["columns"].split(",")))
            left = Table(n, cols[:-1])
            yield n, int(row["weight"]), *cols, _control(left)


def project(path):
    data = "".join("\t".join(map(str, r)) + "\n" for r in records()).encode("ascii")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(compress(data, mtime=0))
    require(decompress(path.read_bytes()) == data, "changed projection")
    return {"records": data.count(b"\n"), "decompressed_sha256": sha256(data).hexdigest()}


def validate(gates):
    full = tuple(records())
    require(full == _named_records(), "sampler has different tables")
    devices = defaultdict(set)
    mass = Counter()
    # All 2^8 joint response patterns arise from the same public
    # geometry. Re-execute each once, then verify the exact lookup.
    dictionary = Table(256, tuple(sum(1 << r for r in range(256) if r >> j & 1) for j in range(8)))
    book = parts(dictionary, aperture)
    observed = tuple(map(tuple, optics(book)))
    require(observed == dictionary.rows(), "optical codebook mismatch")
    for n, w, *cols in full:
        table = Table(n, tuple(cols))
        mass[n] += w
        a, b = Table(n, tuple(cols[:6])), Table(n, tuple([*cols[:5], cols[6]]))
        require(len(a.blocks) == len(b.blocks) == n, "nonunique support")
        base = Table(n, tuple(cols[:5]))
        control = Table(n, (*cols[:5], cols[7]))
        require(len(base.blocks) < n and base.blocks == control.blocks, "wrong target")
        require(
            len({min(x, table.full ^ x) for x in control.columns} - {0}) == 6, "degenerate test"
        )
        require(cols[5].bit_count() == cols[6].bit_count() == cols[7].bit_count(), "marginal")
        device, probes = aperture(table)
        require(probes == book["probes"] and device["apparatus"] == book["apparatus"], "geometry")
        for bits, mask in zip(table.rows(), device["hypotheses"], strict=True):
            word = sum(v << j for j, v in enumerate(bits))
            require(mask == book["hypotheses"][word] and bits == observed[word], "mask lookup")
        devices[n].update(cols)
    # Check each distinct stimulus in each shared circuit once.
    for n, columns in sorted(devices.items()):
        table = Table(n, tuple(sorted(columns)))
        design = parts(table, circuit)
        if gates:
            require(tuple(map(tuple, verilog(design))) == table.rows(), "circuit replay mismatch")
    special = construction("different-starts")
    for build, read in ((aperture, optics), (grating, optics), (circuit, verilog)):
        if build == circuit and not gates:
            continue
        require(
            tuple(map(tuple, read(parts(special, build)))) == special.rows(), "seven-test replay"
        )
    for kind in ("circuit", "grating", "aperture"):
        realize(special, kind).check()
    return {
        "population": HASH,
        "records": len(full),
        "mass": dict(mass),
        "apertures": len(observed),
        "stimuli": {n: len(s) for n, s in sorted(devices.items())},
        "seven_test_rows": special.n,
        "verilog": gates,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--export", type=Path, help="write or check the compact projection")
    group.add_argument("--verilog", action="store_true", help="also check all circuits via Icarus")
    a = p.parse_args()
    print(
        json.dumps(project(a.export) if a.export else validate(a.verilog), indent=2, sort_keys=True)
    )
