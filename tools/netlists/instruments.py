"""Recalibrate both detectors by forcing every named signal in original HDL."""

from __future__ import annotations

import gzip
from hashlib import sha256
import json
import struct

from .devices import N, PEER, require
from .icarus import bench, reconstruct, simulate
from .readout import PAIRS
from .systems import cases, pack, save, write


def declared(folder, name):
    stream = gzip.decompress((folder / f"{name}.u32.gz").read_bytes())
    return stream[: 4 * N]


def simulate_all(folder, name, rows, *, execute):
    meta = json.loads((folder / f"{name}.json").read_text())
    diag, ctrl, wanted = PAIRS[name]
    vectors = sorted(
        {r["capability"][k] for r in rows for k in ("control", "sentinel")} | {diag, ctrl}
    )
    aliases = sorted(
        (f["signal"], f["stuck"], g)
        for g, group in enumerate(meta["classes"])
        for f in group["aliases"]
        if f["signal"] != "healthy"
    )
    order = [(s, b, vectors) for s, b, _ in aliases]
    dest = folder / f"{name}.detectors.gz"
    nominal = declared(folder, name)
    if execute:
        stream = simulate(name, order)
        require(stream[: 4 * N] == nominal, "healthy implementation changed")
        if not dest.exists():
            write(dest, gzip.compress(stream[4 * N :], mtime=0))
    else:
        stream = nominal + gzip.decompress(dest.read_bytes())
    require(stream[4 * N :] == gzip.decompress(dest.read_bytes()), "detector record changed")
    actual = reconstruct(stream, order, meta["outputs"])
    peer = struct.unpack("<65536I", declared(folder, PEER[name]))
    require(peer[diag] & 3 == wanted and peer[ctrl] & 3 != wanted, "wrong nonlinear detector")
    by_group = {0: {v: actual["healthy", 1][v] for v in vectors}}
    for signal, bit, g in aliases:
        data = actual[signal, bit]
        require(data == by_group.setdefault(g, data), "externally equivalent signals disagree")
    require(len(by_group) == len(meta["classes"]), "missing full-library response")
    require(
        all(
            data[diag] & 3 != wanted and data[diag] & 3 == data[ctrl] & 3
            for data in by_group.values()
        ),
        "nonlinear detector admitted a nominal fault",
    )

    def alarms(record, key):
        cap = record["capability"]
        pin, default, v = cap["pin"], cap["bit"], cap[key]
        require(
            ((peer[v] >> pin & 1) ^ default) == int(key == "sentinel"), "unexpected alternate bit"
        )
        bad = sorted(g for g, y in by_group.items() if (y[v] >> pin & 1) != default)
        require(not set(bad).intersection(record["groups"]), "false detection on a declared row")
        return bad

    summary = []
    for record in rows:
        summary.append(
            dict(
                id=record["id"],
                alarms=alarms(record, "sentinel"),
                control_alarms=alarms(record, "control"),
                outside=len(by_group) - 16,
            )
        )
    return dict(
        inputs=vectors,
        forces=len(order),
        words=len(order) * len(vectors),
        stream=sha256(stream).hexdigest(),
        bench=sha256(bench(name, order).encode()).hexdigest(),
    ), summary


def run(folder, *, execute=False):
    population = list(cases(folder))
    info, summary = {}, []
    for name in PEER:
        rows = [r for r in population if r["design"] == name and r["capability"]]
        info[name], records = simulate_all(folder, name, rows, execute=execute)
        summary.extend(records)
        print(name, len(records), "instruments", info[name]["words"], "forced words", flush=True)
    save(folder / "detectors.json", info)
    pack(folder / "alarms.jsonl.gz", summary)
