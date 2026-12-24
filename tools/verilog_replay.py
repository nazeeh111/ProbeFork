#!/usr/bin/env python3
"""Rebuild circuit responses from public JSON with Icarus Verilog.

Accepts a panel, compact matched family or circuit catalog (.jsonl or .jsonl.gz).
Use --check to verify archived response columns or --verilog to inspect a
single generated testbench.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

ARMS = ("left", "right", "control")
PRIMITIVES = {"and": "and", "or": "or", "xor": "xor"}


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _fields(obj, *names):
    if type(obj) is not dict or obj.keys() != set(names):
        raise ValueError(f"Expected fields {', '.join(names)}")


def _array(items, low, high, name):
    if type(items) is not list or not low <= len(items) <= high:
        raise ValueError(f"Invalid array for {name}")


def _index(value, limit, name, minimum=0):
    if type(value) is not int or not minimum <= value < limit:
        raise ValueError(f"Invalid {name}")


def _validate(panel):
    _fields(panel, "domain", "apparatus", "hypotheses", "probes", "invert")
    if panel["domain"] != "circuit":
        raise ValueError("Expected a circuit panel")
    chip = panel["apparatus"]
    _fields(chip, "inputs", "gates", "out")
    width, gates = chip["inputs"], chip["gates"]
    _index(width, 131, "input count", 1)
    _array(gates, 1, 256, "gates")
    size = width + len(gates)
    _index(chip["out"], size, "output wire", width)
    for site, gate in enumerate(gates, width):
        _array(gate, 3, 3, "gate")
        if type(gate[0]) is not str or gate[0] not in PRIMITIVES:
            raise ValueError("Unknown gate")
        for wire in gate[1:]:
            _index(wire, site, "gate input")

    _array(panel["hypotheses"], 1, 128, "hypotheses")
    for fault in panel["hypotheses"]:
        if type(fault) is dict and "stuck" in fault:
            _fields(fault, "site", "stuck")
            _index(fault["stuck"], 2, "stuck bit")
        else:
            _fields(fault, "site", "pin", "source")
            _index(fault["pin"], 2, "pin")
        _index(fault["site"], size, "fault site", width)
        if "source" in fault:
            _index(fault["source"], fault["site"], "replacement wire")

    probes = panel["probes"]
    _array(probes, 1, 2048, "probes")
    _array(panel["invert"], len(probes), len(probes), "invert")
    for query, flip in zip(probes, panel["invert"], strict=True):
        _fields(query, "wire", "vector")
        _index(query["wire"], size, "probe wire")
        _index(query["vector"], 1 << width, "input vector")
        _index(flip, 2, "polarity")


def _module(panel, number, delay):
    _validate(panel)
    chip = panel["apparatus"]
    width, gates = chip["inputs"], chip["gates"]
    n = len(panel["hypotheses"])
    lines = [f"module fixture_{number};", f"  reg [{width - 1}:0] pins;"]
    for i, fault in enumerate(panel["hypotheses"]):
        net = f"w{i}"
        lines.append(f"  wire [{width + len(gates) - 1}:0] {net};")
        lines.append(f"  assign {net}[{width - 1}:0] = pins;")
        for site, (op, a, b) in enumerate(gates, width):
            out = f"{net}[{site}]"
            inputs = [a, b]
            if site == fault["site"]:
                if "stuck" in fault:
                    lines.append(f"  buf ({out}, 1'b{fault['stuck']});")
                    continue
                inputs[fault["pin"]] = fault["source"]
            x, y = inputs
            lines.append(f"  {PRIMITIVES[op]} ({out}, {net}[{x}], {net}[{y}]);")

    lines.append("  initial begin")
    if delay:
        lines.append(f"    #{delay};")
    for query, flip in zip(panel["probes"], panel["invert"], strict=True):
        wire = query["wire"]
        taps = ", ".join(f"w{i}[{wire}]" for i in range(n))
        invert = "~" if flip else ""
        lines.append(f"    pins = {width}'d{query['vector']};")
        # Wait for all zero-delay primitives to settle before sampling.
        lines.append(f'    #1 $display("%b", {invert}{{{taps}}});')
    lines.extend(["  end", "endmodule", ""])
    return "\n".join(lines)


def _bench(panels):
    # Distinct module scopes and nonoverlapping display times allow a single
    # compiler invocation for a bounded group of unrelated catalog entries.
    top = ["module replay;"]
    modules = []
    delay = 0
    for number, panel in enumerate(panels):
        top.append(f"  fixture_{number} f{number}();")
        modules.append(_module(panel, number, delay))
        delay += len(panel["probes"])
    return "\n".join([*top, "endmodule", *modules])


def to_verilog(panel: dict) -> str:
    """Emit a self-contained testbench with a separate netlist for each fault."""
    return _bench([panel])


def _run(command, cwd):
    try:
        result = subprocess.run(
            command, cwd=cwd, text=True, capture_output=True, timeout=300, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{command[0]} timed out") from exc
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed with {result.stderr.strip()}")
    return result.stdout


def _simulate(panels):
    # Each independent fault expands to a separate gate network. Limit
    # simultaneous elaboration for the larger parity-lift examples.
    for panel in panels:
        _validate(panel)
    if any(len(p["hypotheses"])*len(p["apparatus"]["gates"])>4096 for p in panels):
        results=[]
        for p in panels:
            chunk=max(1,4096//len(p["apparatus"]["gates"]))
            rows=[]
            for i in range(0,len(p["hypotheses"]),chunk):
                sub=dict(p,hypotheses=p["hypotheses"][i:i+chunk])
                rows.extend(_simulate([sub])[0])
            results.append(rows)
        return results
    source = _bench(panels)
    compiler, runtime = shutil.which("iverilog"), shutil.which("vvp")
    if not compiler or not runtime:
        raise RuntimeError("Install Icarus Verilog with iverilog and vvp on PATH")
    with TemporaryDirectory(
        prefix="probefork-", ignore_cleanup_errors=True
    ) as directory:
        cwd = Path(directory)
        (cwd / "panel.v").write_text(source, encoding="ascii")
        command = [str(Path(compiler).absolute())]
        # Some relocatable distributions pass unquoted helper paths to a shell.
        helpers = Path(compiler).absolute().parent.parent / "lib" / "ivl"
        if " " in str(helpers) and (helpers / "ivl").is_file():
            (cwd / "ivl").symlink_to(helpers, target_is_directory=True)
            command.append("-Bivl")
        _run(command + ["-g2005", "-s", "replay", "-o", "sim", "panel.v"], cwd)
        output = _run([str(Path(runtime).absolute()), "sim"], cwd)
    return _decode(panels, output)


def _decode(panels, output):
    lines = iter(output.splitlines())
    result = []
    for panel in panels:
        n, m = len(panel["hypotheses"]), len(panel["probes"])
        cols = list(islice(lines, m))
        if len(cols) != m or any(len(c) != n or set(c) - {"0", "1"} for c in cols):
            raise RuntimeError("Incomplete or nonbinary simulator output")
        result.append([list(map(int, row)) for row in zip(*cols, strict=True)])
    if next(lines, None) is not None:
        raise RuntimeError("Excess simulator output")
    return result


def replay(panel: dict) -> list[list[int]]:
    """Simulate every hypothesis and measurement, including sensor polarity."""
    return _simulate([panel])[0]


def _combined(family):
    """List shared probes once, followed by each of the three additions."""
    _fields(family, "base", "slot", "arms")
    _fields(family["arms"], *ARMS)
    base = family["base"]
    _validate(base)
    _index(family["slot"], len(base["probes"]) + 1, "slot")
    probes, flips = base["probes"].copy(), base["invert"].copy()
    for key in ARMS:
        pair = family["arms"][key]
        _array(pair, 2, 2, "arm")
        probes.append(pair[0])
        flips.append(pair[1])
    return dict(base, probes=probes, invert=flips)


def _split(family, rows):
    slot = family["slot"]
    m = len(family["base"]["probes"])
    result = {"base": [row[:m] for row in rows]}
    for j, key in enumerate(ARMS, m):
        result[key] = [row[:slot] + [row[j]] + row[slot:m] for row in rows]
    return result


def replay_family(family: dict) -> dict[str, list[list[int]]]:
    """Reconstruct all four response matrices in public measurement order."""
    return _split(family, replay(_combined(family)))


def _payload(record):
    if type(record) is not dict or record.get("domain", "circuit") != "circuit":
        raise ValueError("Expected a circuit record")
    if "family" in record and "panel" in record:
        raise ValueError("Ambiguous record")
    if "family" in record:
        return record["family"], True
    if "panel" in record:
        return record["panel"], False
    return record, "base" in record


def check_record(record: dict, matrices: dict) -> None:
    """Compare every archived response bit with the independent simulation."""
    columns = record.get("columns")
    _fields(columns, *matrices)
    for arm, rows in matrices.items():
        masks = columns[arm]
        n, m = len(rows), len(rows[0])
        if "n" in record:
            _index(record["n"], n + 1, "catalog hypothesis count", n)
        if "m" in record:
            base_count = m if arm == "base" else m - 1
            _index(record["m"], base_count + 1, "catalog base probe count", base_count)
        _array(masks, m, m, f"{arm} columns")
        for j, mask in enumerate(masks):
            _index(mask, 1 << n, "response column")
            for i, row in enumerate(rows):
                if row[j] != (mask >> i) & 1:
                    raise ValueError(f"Mismatch in {arm}, hypothesis {i}, probe {j}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verilog", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--jsonl", action="store_true", help="Force JSON Lines input")
    args = parser.parse_args()
    path = args.input
    lines = args.jsonl or path.name.endswith((".jsonl", ".jsonl.gz"))
    if lines and args.verilog:
        parser.error("--verilog requires one JSON object")
    opener = gzip.open if path.suffix == ".gz" else open
    records = panels = responses = 0
    line = None
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            source = enumerate(stream if lines else [stream.read()], 1)
            while batch := list(islice(source, 8)):
                jobs, circuits = [], []
                for line, text in batch:
                    record = json.loads(text, object_pairs_hook=_unique_fields)
                    payload, family = _payload(record)
                    panel = _combined(payload) if family else payload
                    _validate(panel)
                    if args.verilog:
                        print(to_verilog(panel), end="")
                        return
                    jobs.append((line, record, payload, family))
                    circuits.append(panel)
                for job, rows in zip(jobs, _simulate(circuits), strict=True):
                    line, record, payload, family = job
                    key = "random" if "panel" in record else "rows"
                    matrices = _split(payload, rows) if family else {key: rows}
                    if args.check:
                        check_record(record, matrices)
                        records += 1
                        panels += len(matrices)
                        responses += sum(len(x) * len(x[0]) for x in matrices.values())
                    else:
                        print(json.dumps(matrices))
            if line is None:
                raise ValueError("Empty JSONL file")
        if args.check:
            totals = {"records": records, "panels": panels, "responses": responses}
            print(json.dumps(totals))
    except (ValueError, OSError, RuntimeError, EOFError) as exc:
        where = f"{path}:{line}" if lines and line else path
        parser.error(f"{where} {exc}")


if __name__ == "__main__":
    main()
