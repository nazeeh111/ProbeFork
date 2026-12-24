"""Independent original RTL replay. The injected source nets are untouched.

Only pinned source code can reach the compiler. Stimuli use integer literals.
The saved output stream permits review without installing an HDL tool.
"""

from __future__ import annotations

from collections import defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

from .devices import DESIGNS, DIGESTS, N, PEER, SCRATCH, require, source
from .library import build, response
from .systems import save, write


def distinguish_inputs(lib):
    """Choose at least one concrete separating input per pair of nominal classes."""
    blocks = [list(range(len(lib.words)))]
    inputs = []
    while blocks:
        i, j = blocks[0][:2]
        for x, y in zip(lib.words[i], lib.words[j], strict=True):
            if x != y:
                mask = int.from_bytes(x, "little") ^ int.from_bytes(y, "little")
                v = (mask & -mask).bit_length() - 1
                break
        else:
            raise ValueError("aliased classes")
        inputs.append(v)
        next_blocks = []
        for group in blocks:
            bins = defaultdict(list)
            for g in group:
                bins[response(lib.words[g], v)].append(g)
            next_blocks.extend(members for members in bins.values() if len(members) > 1)
        blocks = next_blocks
    return inputs


def trace_order(rows, witnesses, faults):
    """All published observations, the new capabilities and class witnesses."""
    need = {f: set(witnesses) for f in faults if f[0] != "healthy"}
    for row in rows:
        vectors = {test[1] for menu in row["measurements"].values() for test in menu}
        if row.get("capability"):
            vectors.update(row["capability"][k] for k in ("sentinel", "control"))
        for fault in row["faults"]:
            if fault["signal"] != "healthy":
                need[(fault["signal"], fault["stuck"])].update(vectors)
    return [(name, bit, sorted(inputs)) for (name, bit), inputs in sorted(need.items())]


def bench(name, order):
    """Apply force/release directly to named nets in the unmodified RTL."""
    if name == DESIGNS[0]:
        width = 21
        inst = (
            "priority_encoder #(.WIDTH(16), .LSB_HIGH_PRIORITY(0)) dut("
            ".input_unencoded(x), .output_valid(y[0]), .output_encoded(y[4:1]), "
            ".output_unencoded(y[20:5]));"
        )
    else:
        width = 9 if name.startswith("add") else 16
        inst = f"{name} dut(.A(x[7:0]), .B(x[15:8]), .O(y));"
    lines = [
        "module check;",
        "reg [15:0] x;",
        f"wire [{width - 1}:0] y;",
        "integer i;",
        inst,
        "initial begin",
        "for (i=0;i<65536;i=i+1) begin",
        '  x=i; #1 $display("%b", y);',
        "end",
    ]
    for signal, bit, vectors in order:
        require(
            re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*(?:\[[0-9]+\]){0,2}", signal),
            "illegal signal token",
        )
        require(type(bit) is int and bit in (0, 1), "illegal stuck polarity")
        lines.append(f"force dut.{signal} = 1'b{bit};")
        for v in vectors:
            require(type(v) is int and 0 <= v < N, "invalid stimulus")
            lines.append(f'x=16\'d{v}; #1 $display("%b", y);')
        # Restoration matters for aliases and for array word assignments.
        lines.append(f"release dut.{signal}; #1;")
    lines.extend(["end", "endmodule"])
    return "\n".join(lines) + "\n"


def compact(name, order):
    """One compiled loop per signal for the complete-library replay."""
    vectors = order[0][2]
    size = len(vectors)
    require(size > 0 and all(x[2] == vectors for x in order), "expected one vector inventory")
    require(all(type(v) is int and 0 <= v < N for v in vectors), "malformed input vector")
    skeleton = bench(name, [(s, b, []) for s, b, _ in order])
    body = []
    for line in skeleton.splitlines():
        if line == "integer i;":
            body.append(f"reg [15:0] corpus[0:{size - 1}];")
        body.append(line)
        if line == "initial begin":
            body.extend(f"corpus[{j}]=16'd{v};" for j, v in enumerate(vectors))
        if line.startswith("force dut."):
            body.append(f"for(i=0;i<{size};i=i+1) begin")
            body.append('  x=corpus[i]; #1 $display("%b", y);')
            body.append("end")
    return "\n".join(body) + "\n"


def simulate(name, order, *, sweep=False):
    # These are the only possible module names. No untrusted chip description
    # is accepted as a source file or as free-form HDL.
    module = source(name)
    compiler, runtime = shutil.which("iverilog"), shutil.which("vvp")
    if not compiler or not runtime:
        raise RuntimeError("Icarus Verilog requires both iverilog and vvp")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=SCRATCH, prefix="ivl-", ignore_cleanup_errors=True) as directory:
        root = Path(directory)
        (root / "source.v").write_bytes(module.encode("ascii"))
        fixture = compact(name, order) if sweep else bench(name, order)
        (root / "check.v").write_text(fixture, encoding="ascii")
        command = [str(Path(compiler).absolute())]
        helpers = Path(compiler).absolute().parent.parent / "lib" / "ivl"
        if " " in str(helpers) and (helpers / "ivl").is_file():
            (root / "ivl").symlink_to(helpers, target_is_directory=True)
            command.append("-Bivl")
        env = dict(os.environ, TMPDIR=".")
        subprocess.run(
            [*command, "-g2012", "-s", "check", "-o", "sim", "source.v", "check.v"],
            cwd=root,
            env=env,
            check=True,
            timeout=900,
        )
        run = subprocess.run(
            [str(Path(runtime).absolute()), "sim"],
            cwd=root,
            env=env,
            check=True,
            capture_output=True,
            timeout=7200 if sweep else 1800,
        )
    words = run.stdout.splitlines()
    require(len(words) == N + sum(len(v) for _, _, v in order), "wrong number of simulator outputs")
    width = 21 if name == DESIGNS[0] else 9 if name.startswith("add") else 16
    if any(len(s) != width or set(s) - {48, 49} for s in words):
        raise ValueError("nonbinary or malformed Icarus response")
    return b"".join(struct.pack("<I", int(s, 2)) for s in words)


def reconstruct(stream, order, width):
    required = N + sum(len(v) for _, _, v in order)
    require(len(stream) == required * 4, "wrong simulator stream length")
    words = struct.unpack(f"<{required}I", stream)
    require(max(words) < 1 << width, "invalid observation width")
    out = {("healthy", 1): words[:N]}
    offset = N
    for name, bit, vectors in order:
        out[name, bit] = dict(zip(vectors, words[offset : offset + len(vectors)], strict=True))
        offset += len(vectors)
    return out


def extract(outputs, test):
    """Independent parity calculation from the actual simulator output word."""
    mask, v, inv = test
    y = outputs[v]
    answer = inv
    while mask:
        if mask & 1:
            answer ^= y & 1
        mask >>= 1
        y >>= 1
    return answer


def check_bits(row, outputs, other=None):
    """Check every published bit and both added test options directly."""
    bits = 0
    for arm, menu in row["measurements"].items():
        for j, test in enumerate(menu):
            c = row["columns"][arm][j]
            for i, fault in enumerate(row["faults"]):
                values = outputs[fault["signal"], fault["stuck"]]
                require(extract(values, test) == (c >> i & 1), "declared column disagrees with RTL")
                bits += 1
            if other is not None:
                require(
                    extract(other, test) == row["peer"][arm][j], "alternate word disagrees with RTL"
                )
    if other is not None and (new := row["capability"]):
        for name, changes in (("control", False), ("sentinel", True)):
            v, j, bit = new[name], new["pin"], new["bit"]
            for fault in row["faults"]:
                y = outputs[fault["signal"], fault["stuck"]][v]
                require((y >> j & 1) == bit, "added measurement was not constant")
            require((other[v] >> j & 1) == bit ^ changes, "wrong withheld capability")
    return bits


def run_design(folder, name, execute=False):
    lib = build(name)
    manifest = json.loads((folder / f"{name}.json").read_text())
    require(manifest["sha256"] == DIGESTS[name], "different module digest")
    for k, v in lib.manifest().items():
        require(v == manifest[k], "circuit manifest changed")
    with gzip.open(folder / f"{name}.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    witnesses = distinguish_inputs(lib)
    faults = {(f.signal, f.stuck): g for g, group in enumerate(lib.aliases) for f in group}
    order = trace_order(rows, witnesses, faults)
    dest = folder / (name + ".u32.gz")
    if execute:
        stream = simulate(name, order)
        if dest.exists():
            require(stream == gzip.decompress(dest.read_bytes()), "Icarus result changed")
    else:
        stream = gzip.decompress(dest.read_bytes())
    width = len(lib.chip.outputs)
    actual = reconstruct(stream, order, width)
    healthy = actual["healthy", 1]
    for i, y in enumerate(healthy):
        require(response(lib.nominal(), i) == y, f"{name} healthy arithmetic disagrees at {i}")
    signatures = {}
    for key, values in actual.items():
        g = faults[key]
        if key[0] != "healthy":
            for i, y in values.items():
                expected = response(lib.words[g], i)
                require(
                    y == expected,
                    f"{name} stuck response disagrees at {key} {i}: {y} vs {expected}",
                )
        sig = tuple(values[i] for i in witnesses)
        require(signatures.setdefault(sig, g) == g, "insufficient discrimination")
    require(len(signatures) == len(lib.words), "RTL class count differs")
    declared = sum(check_bits(row, actual) for row in rows)
    if execute and not dest.exists():
        write(dest, gzip.compress(stream, mtime=0))
    note = dict(
        module=name,
        nominal_inputs=N,
        named_faults=len(order),
        witnesses=witnesses,
        healthy_bits=N * width,
        injected_words=len(stream) // 4 - N,
        injected_bits=(len(stream) // 4 - N) * width,
        nominal_classes=len(signatures),
        panel_bits=declared,
        source_sha256=DIGESTS[name],
        stream_sha256=sha256(stream).hexdigest(),
        testbench_sha256=sha256(bench(name, order).encode("ascii")).hexdigest(),
    )
    save(folder / (name + ".rtl.json"), note)
    print(
        name,
        N,
        "nominal vectors,",
        note["injected_words"],
        "forced words,",
        declared,
        "declared bits",
        flush=True,
    )
    return rows, actual


def run(folder, execute=False):
    streams = {name: run_design(folder, name, execute) for name in DESIGNS}
    total = peer_bits = witness = 0
    for name, (rows, outputs) in streams.items():
        other = streams[PEER[name]][1]["healthy", 1] if name in PEER else None
        for row in rows:
            total += check_bits(row, outputs, other)
            if other:
                peer_bits += sum(map(len, row["measurements"].values()))
                witness += int(bool(row["capability"]))
    print(
        total,
        "nominal-library panel bits,",
        peer_bits,
        "omitted-design bits,",
        witness,
        "control/sentinel comparisons",
        flush=True,
    )
