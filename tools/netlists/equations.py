"""A Yosys combinational miter over the local equations of every named signal.

Cut at every reviewed driver, feed both networks the same arbitrary internal
values, and compare the values computed *before* each cut as well as the
observed output word. See EQUIVALENCE.md for the induction argument.
"""

from __future__ import annotations

from collections import Counter
import gzip
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .devices import DESIGNS, SCRATCH, device, require, source
from .systems import save, write


def encoder(text, sites):
    """Split source-level stage vectors into the driven and sensed nets."""
    ports = "    input  wire [WIDTH-1:0]"
    header = (
        f"    input wire [{len(sites) - 1}:0] pf_cut, output wire [{len(sites) - 1}:0] pf_next,\n"
    )
    require(text.count(ports) == 1 and text.count("endgenerate") == 1, "different encoder ports")
    text = text.replace(ports, header + ports)
    body = []
    for bus, number in (("stage_enc", 4), ("stage_valid", 2)):
        declaration = f"wire [W/2-1:0] {bus}[LEVELS-1:0];"
        require(
            text.count(declaration) == 1 and text.count("assign " + bus + "[") == number,
            "unknown encoder driver",
        )
        text = text.replace(
            declaration, declaration + "\n" + declaration.replace(bus, "pf_raw_" + bus)
        )
        text = text.replace("assign " + bus + "[", "assign pf_raw_" + bus + "[")
    for bit, signal in enumerate(sites):
        body.append(f"assign {signal} = pf_cut[{bit}];")
        body.append(f"assign pf_next[{bit}] = pf_raw_{signal};")
    return text.replace("endgenerate", "endgenerate\n" + "\n".join(body))


def arithmetic(name, text, sites):
    """Redirect each continuous assignment or cell output, then drive its loads."""
    ports = rf"module\s+{name}\s*\(\s*A,\s*B,\s*O\s*\);"
    header = (
        f"module {name}(A,B,O,pf_cut,pf_next);\n"
        f"input [{len(sites) - 1}:0] pf_cut; output [{len(sites) - 1}:0] pf_next;"
    )
    text, n = re.subn(ports, header, text)
    require(n == 1, "different arithmetic ports")
    main, tail = text.split("endmodule", 1)
    hit = Counter()
    where = {s: i for i, s in enumerate(sites)}

    def redirect(match):
        start, signal, end = match.groups()
        if signal not in where:
            return match.group()
        hit[signal] += 1
        return start + f"pf_next[{where[signal]}]" + end

    main = re.sub(r"(assign\s+)(\w+(?:\[\d+\])?)(\s*=)", redirect, main)
    main = re.sub(r"(\.Y[CS]?\()(\w+(?:\[\d+\])?)(\))", redirect, main)
    require(hit == Counter(sites), "missing or repeated source cutpoint")
    drive = [f"assign {s} = pf_cut[{i}];" for i, s in enumerate(sites)]
    return main + "\n".join(drive) + "\nendmodule" + tail


def fixture(name, *, mutant=False):
    original = source(name)
    t = device(name)
    sites = sorted(t.names)
    index = {t.names[s]: k for k, s in enumerate(sites)}
    require(len(index) == len(sites) and len(sites) > 0, "duplicate site")
    if name == DESIGNS[0]:
        edited = encoder(original, sites)
        app = (
            "priority_encoder #(.WIDTH(16),.LSB_HIGH_PRIORITY(0)) dut("
            ".input_unencoded(x),.output_valid(y[0]),.output_encoded(y[4:1]),"
            ".output_unencoded(y[20:5]),.pf_cut(c),.pf_next(raw));"
        )
    else:
        edited = arithmetic(name, original, sites)
        app = f"{name} dut(.A(x[7:0]),.B(x[15:8]),.O(y),.pf_cut(c),.pf_next(raw));"
    n = len(sites)
    out = [
        edited,
        f"module pf_miter(input [15:0] x, input [{n - 1}:0] c, output mismatch);",
        f"wire [{len(t.outputs) - 1}:0] y, out;",
        f"wire [{n - 1}:0] raw, expect_driver;",
        f"wire [{16 + len(t.gates)}:0] g;",
        "assign g[16:0] = {1'b1,x};",
        app,
    ]
    for k, (kind, a, b) in enumerate(t.gates, 17):
        require(0 <= a < k and 0 <= b < k, "noncausal primitive")
        op = {"and": "&", "or": "|", "xor": "^"}[kind]
        expression = f"g[{a}] {op} g[{b}]"
        if k in index:
            i = index[k]
            # Challenge the checker by replacing the first equation by zero.
            expr = "1'b0" if mutant and i == 0 else expression
            out.append(f"assign expect_driver[{i}] = {expr};")
            expression = f"c[{i}]"
        out.append(f"assign g[{k}] = {expression};")
    for j, k in enumerate(t.outputs):
        out.append(f"assign out[{j}] = g[{k}];")
    out.extend(("assign mismatch = (|(raw ^ expect_driver)) | (|(out ^ y));", "endmodule"))
    return ("\n".join(out) + "\n").encode("ascii")


def command(mutant):
    end = "-falsify" if mutant else "-verify"
    return (
        "read_verilog -defer -sv circuit.v; prep -top pf_miter -flatten; opt -full; "
        "check -assert; sat -set-def-inputs -prove mismatch 0 -show-inputs " + end
    )


def execute_yosys(name, mutant):
    yosys = shutil.which("yosys")
    if not yosys:
        raise RuntimeError("install Yosys for the equation check")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=SCRATCH, prefix="sat-", ignore_cleanup_errors=True) as folder:
        (Path(folder) / "circuit.v").write_bytes(fixture(name, mutant=mutant))
        outcome = subprocess.run(
            [str(Path(yosys).absolute()), "-QT", "-p", command(mutant)],
            cwd=folder,
            timeout=1200,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if outcome.returncode:
            raise RuntimeError(outcome.stdout[-2500:].decode("utf8", errors="replace"))
        return outcome.stdout


def validate(log, mutant):
    success = b"SAT proof finished - no model found: SUCCESS!"
    failure = b"SAT proof finished - model found: FAIL!"
    require(
        log.count(success) == int(not mutant) and log.count(failure) == int(mutant),
        "wrong SAT diagnosis",
    )
    require(b"ERROR:" not in log and b"timeout" not in log.lower(), "incomplete equation check")
    require(b"Warning:" not in log, "unresolved compiler warning")
    require(b"/Users/" not in log and b"/home/" not in log, "unexpected local file name")


def run(folder, *, execute=False):
    results = {}
    for name in DESIGNS:
        sites = sorted(device(name).names)
        current = {}
        for mutant in (False, True):
            label = "mutant" if mutant else "equivalence"
            path = folder / f"{name}.{label}.log.gz"
            new = execute and not path.exists()
            if execute:
                log = execute_yosys(name, mutant)
                validate(log, mutant)
            if new:
                write(path, gzip.compress(log, mtime=0))
            old = gzip.decompress(path.read_bytes())
            validate(old, mutant)
            current[label] = dict(
                fixture=sha256(fixture(name, mutant=mutant)).hexdigest(),
                command=command(mutant),
                log=sha256(old).hexdigest(),
                counterexample=mutant,
            )
        results[name] = dict(cutpoints=sites, mutated=sites[0], **current)
        print(
            name, len(sites), "named drivers. Equivalence passed and mutation detected.", flush=True
        )
    save(folder / "equations.json", results)
