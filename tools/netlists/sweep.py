"""Extra Icarus pass over every installed input and every named stuck fault."""

from __future__ import annotations

import gzip
from hashlib import sha256

from .devices import DESIGNS, N, require
from .icarus import compact, reconstruct, simulate
from .library import build, response
from .systems import ROLES, cases, observe, save, write


def collect(folder, name, rows, *, execute):
    lib = build(name)
    vectors = sorted(
        {v for row in rows for menu in row["measurements"].values() for _, v, _ in menu}
    )
    aliases = sorted(
        (f.signal, f.stuck, g)
        for g, group in enumerate(lib.aliases)
        for f in group
        if f.signal != "healthy"
    )
    order = [(s, b, vectors) for s, b, g in aliases]
    dest = folder / (name + ".sweep.gz")
    correct = gzip.decompress((folder / (name + ".u32.gz")).read_bytes())[: N * 4]
    if execute:
        stream = simulate(name, order, sweep=True)
        require(stream[: N * 4] == correct, "changed nominal responses")
    else:
        stream = correct + gzip.decompress(dest.read_bytes())
    actual = reconstruct(stream, order, len(lib.chip.outputs))
    for s, b, g in aliases:
        for v, y in actual[s, b].items():
            require(response(lib.words[g], v) == y, "full-library force mismatch")
    panels = []
    for row in rows:
        for side in ROLES[row["regime"]]:
            probes = row["measurements"][side]
            words = [sum(observe(w, q) << j for j, q in enumerate(probes)) for w in lib.words]
            panels.append(dict(id=row["id"] + "/" + side, words=words))
    if dest.exists():
        require(stream[N * 4 :] == gzip.decompress(dest.read_bytes()), "RTL output changed")
    elif execute:
        write(dest, gzip.compress(stream[N * 4 :], mtime=0))
    print(name, len(aliases), "forces", len(vectors), "inputs", len(panels), "panels", flush=True)
    return dict(
        forces=len(aliases),
        inputs=len(vectors),
        testbench=sha256(compact(name, order).encode("ascii")).hexdigest(),
        stream=sha256(stream).hexdigest(),
    ), panels


def run(folder, *, execute=False):
    data = list(cases(folder))
    info, panels = {}, []
    for name in DESIGNS:
        summary, group = collect(
            folder, name, [r for r in data if r["design"] == name], execute=execute
        )
        info[name] = summary
        panels.extend(group)
    from .systems import pack

    save(folder / "sweep.json", info)
    pack(folder / "expanded.jsonl.gz", panels)
