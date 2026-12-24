"""Recompile the compact all-profile sampler and test its physical building blocks."""

import argparse
import json
from collections import Counter, defaultdict
from gzip import compress, decompress
from hashlib import sha256
from pathlib import Path

from probefork import Panel, Table
from probefork.profiles import _joint, _records
from probefork.realize import aperture, circuit
from tools.census import read
from tools.optical_replay import replay as optics
from tools.verilog_replay import replay as gates


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def parts(table, constructor):
    spec, probes = constructor(table)
    p = Panel.from_dict(dict(**spec, probes=probes, invert=[0] * len(probes)))
    require(p.compile() == table, "public simulator changed")
    return p.as_dict()


def export(path):
    """Project the census onto the columns needed for sampling, without oracle values."""
    rows = list(read())
    require(len(rows) == 3338 and sum(row[1] for row in rows) == 356352, "census changed")
    raw = "".join(f"{n}\t{w}\t{x}\t{y}\n" for n, w, x, y, _, _ in rows).encode("ascii")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(compress(raw, mtime=0))
    require(decompress(path.read_bytes()) == raw, "unexpected existing projection")
    return {"records": len(rows), "decompressed_sha256": sha256(raw).hexdigest()}


def validate(verilog):
    # For each site code check all seven detectors in one independent
    # cross-term calculation. Each device uses a subset of these masks.
    book = Table(128, tuple(sum(1 << i for i in range(128) if i >> j & 1) for j in range(7)))
    library = parts(book, aperture)
    expected = tuple(map(tuple, optics(library)))
    require(expected == book.rows(), "physical lookup entries")
    loaded = tuple(tuple(row[:4]) for row in read())
    require(loaded == _records(), "packaged data differ from population")
    mass = Counter()
    devices = defaultdict(set)
    profiles = 0
    named = 0
    digest = sha256()
    for n, w, a, b in loaded:
        mass[n] += w
        table = _joint(a, b)
        require(table.n == n and table.m == 7, "wrong panel shape")
        devices[n].update(table.columns)
        design, probes = aperture(table)
        require(
            probes == library["probes"] and design["apparatus"] == library["apparatus"],
            "optical geometry changed",
        )
        arms = [[], []]
        for row, mask in zip(table.rows(), design["hypotheses"], strict=True):
            code = sum(v << j for j, v in enumerate(row))
            require(
                expected[code] == row and library["hypotheses"][code] == mask,
                "optical building block",
            )
            for k in (0, 1):
                arms[k].append((code & 15) | (((code >> (4 + k)) & 1) << 4))
        require([sum(1 << x for x in arm) for arm in arms] == [a, b], "support changed")
        require(all(len(set(v)) == n for v in arms), "duplicate full rows")
        old, x, y, z = Table(n, table.columns[:4]), *table.columns[4:]
        require(
            len(old.blocks) < n and Table(n, (*old.columns, z)).blocks == old.blocks,
            "control partition mismatch",
        )
        require(x.bit_count() == y.bit_count() == z.bit_count(), "marginal mismatch")
        for c in (x, y, z):
            require(
                len({min(t, old.full ^ t) for t in (*old.columns, c)} - {0}) == 5, "degenerate cut"
            )
        same = True
        for batch in range(32):
            u, v = ([word & batch for word in arm] for arm in arms)
            left, right = Counter(u), Counter(v)
            if batch.bit_count() <= 2:
                require(left == right, "labeled counts changed")
            require(sorted(left.values()) == sorted(right.values()), "profile changed")
            same &= all((left[i] == 1) == (right[j] == 1) for i, j in zip(u, v, strict=True))
            profiles += 1
        if same:
            named += w
        digest.update(bytes(arms[0]) + bytes(arms[1]))
    require(named == 0 and sum(mass.values()) == 356352, "unexpected population")
    for n, cols in sorted(devices.items()):
        # The gate network depends on n alone. Test all detector stimuli
        # encountered with this n, including the additional control.
        cols = sorted(cols)
        for i in range(0, len(cols), 512):
            part = Table(n, tuple(cols[i : i + 512]))
            panel = parts(part, circuit)
            if verilog:
                require(tuple(map(tuple, gates(panel))) == part.rows(), "independent gate mismatch")
    return {
        "records": len(loaded),
        "pairs_by_size": mass,
        "profiles": profiles,
        "named": named,
        "response_digest": digest.hexdigest(),
        "apertures": len(expected),
        "stimuli_by_size": {n: len(s) for n, s in devices.items()},
        "verilog": verilog,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verilog", action="store_true")
    group.add_argument("--export", type=Path, help="write or check a compact census .tsv.gz")
    args = p.parse_args()
    result = export(args.export) if args.export is not None else validate(args.verilog)
    print(json.dumps(result, sort_keys=True, indent=2))
