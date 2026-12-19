"""Differential simulation and a four-input multiplexer outside the generator."""

import gzip
import json
import random
import shutil
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from probefork.core import Panel
from probefork.domains import circuit
from probefork.generate import Family, draw, generate
from probefork.oracle import Oracle
from tools import verilog_replay as verilog

ROOT = Path(__file__).resolve().parents[1]
MUX = ROOT / "examples" / "circuit" / "mux.json"
CLI = [sys.executable, "-I", "-S", str(ROOT / "tools" / "verilog_replay.py")]
ICARUS = pytest.mark.skipif(
    not (shutil.which("iverilog") and shutil.which("vvp")),
    reason="Icarus Verilog (iverilog and vvp) required for differential simulation",
)


def fixture():
    return json.loads(MUX.read_text(encoding="utf-8"))


def roots(rows, budget=3):
    """Enumerate trees on actual signatures, independently of the bit-mask DP."""
    choices = set(range(len(rows[0])))

    def score(live, first, remaining, depth):
        total = 0
        for bit in (0, 1):
            branch = [r for r in live if r[first] == bit]
            if not branch:
                continue
            if all(r == branch[0] for r in branch):
                total += len(branch)
            elif depth > 1:
                total += max(
                    score(branch, j, remaining - {j}, depth - 1) for j in remaining
                )
        return total

    return [score(rows, j, choices - {j}, budget) for j in sorted(choices)]


def test_mux_changes_first_measurement():
    family = Family.from_dict(fixture())
    family.check()
    counts = {
        "base": [9, 5, 7, 4, 10, 5, 10, 5],
        "left": [6, 5, 8, 4, 7, 5, 7, 7, 6],
        "right": [6, 5, 7, 4, 8, 5, 7, 7, 6],
        "control": [9, 7, 10, 6, 10, 7, 10, 10, 10],
    }
    for name, expected in counts.items():
        table = getattr(family, name).compile()
        assert roots(table.rows()) == expected
        assert [q.solved for q in Oracle(table).q(3)] == expected
    left, right = family.left.compile().rows(), family.right.compile().rows()

    def hist(rows, indices):
        return Counter(tuple(row[i] for i in indices) for row in rows)

    assert all(hist(left, ij) == hist(right, ij) for ij in combinations(range(9), 2))
    assert hist(left, (2, 4, 8))[0, 0, 0] == 4
    assert hist(right, (2, 4, 8))[0, 0, 0] == 3


@ICARUS
def test_mux_standalone():
    result = subprocess.run(
        [*CLI, str(MUX)], check=True, capture_output=True, text=True
    )
    matrices = json.loads(result.stdout)
    family = Family.from_dict(fixture())
    assert set(matrices) == {"base", "left", "right", "control"}
    for k, rows in matrices.items():
        assert rows == [list(row) for row in getattr(family, k).compile().rows()]


@ICARUS
def test_mux_all_vectors():
    panel = fixture()["base"]
    chip = panel["apparatus"]
    # A fault on an unused extra gate leaves the functional circuit intact.
    chip["gates"].append(["xor", 0, 0])
    panel["hypotheses"].append({"site": 15, "stuck": 0})
    panel["probes"] = [{"wire": 14, "vector": v} for v in range(64)]
    panel["invert"] = [0] * 64
    rows = verilog.replay(panel)
    assert rows[-1] == [(v >> (v >> 4)) & 1 for v in range(64)]
    assert len(set(map(tuple, rows))) == 13
    assert rows == [list(row) for row in Panel.from_dict(panel).compile().rows()]


@ICARUS
@pytest.mark.parametrize("mode", ["train", "mechanism", "structure"])
@pytest.mark.parametrize("n", [8, 16, 24])
def test_whole_bank(mode, n):
    data = circuit.bank(random.Random(0), n, mode)
    probes = data["base"] + data["extra"]
    assert data["base"] and data["extra"]
    assert len(data["bits"]) == len(probes)
    assert all(("pin" in h) == (mode == "mechanism") for h in data["hypotheses"])
    panel = {
        "domain": "circuit",
        "apparatus": data["apparatus"],
        "hypotheses": data["hypotheses"],
        "probes": probes,
        "invert": [j % 2 for j in range(len(probes))],
    }
    rows = verilog.replay(panel)
    assert rows == [list(row) for row in Panel.from_dict(panel).compile().rows()]
    assert rows == [
        [((col >> i) & 1) ^ (j % 2) for j, col in enumerate(data["bits"])]
        for i in range(n)
    ]


@ICARUS
def test_structure_is_sum_parity():
    panel = draw(0, mode="structure").as_dict()
    chip = panel["apparatus"]
    # Extract primary pin ordering at the five propagate gates.
    pairs = [(a, b) for op, a, b in chip["gates"] if op == "xor" and max(a, b) < 10]
    assert sorted(x for pair in pairs for x in pair) == list(range(10))

    def operand(v, k):
        return sum(((v >> pair[k]) & 1) << j for j, pair in enumerate(pairs))

    chip["gates"].append(["xor", 0, 0])
    panel["hypotheses"] = [{"site": chip["out"] + 1, "stuck": 0}]
    panel["probes"] = [{"wire": chip["out"], "vector": v} for v in range(1024)]
    panel["invert"] = [0] * 1024
    assert verilog.replay(panel) == [
        [(operand(v, 0) + operand(v, 1)).bit_count() % 2 for v in range(1024)]
    ]


@ICARUS
def test_catalog_replay(tmp_path):
    path = tmp_path / "catalog.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for mode in ("train", "mechanism", "structure"):
            family = generate(0, mode=mode)
            columns = {
                arm: getattr(family, arm).compile().columns
                for arm in ("base", "left", "right", "control")
            }
            print(
                json.dumps({"family": family.as_dict(), "columns": columns}),
                file=stream,
            )
        panel = draw(0, extra=True)
        columns = {"random": panel.compile().columns}
        print(json.dumps({"panel": panel.as_dict(), "columns": columns}), file=stream)
    result = subprocess.run(
        [*CLI, "--check", str(path)], check=True, capture_output=True, text=True
    )
    assert json.loads(result.stdout) == {
        "records": 4,
        "panels": 13,
        "responses": 12 * (3 * (8 + 3 * 9) + 9),
    }


def test_detect_archived_column_error():
    record = {"n": 2, "m": 1, "columns": {"random": [0b01, 0b10]}}
    rows = {"random": [[1, 0], [0, 1]]}
    verilog.check_record(record, rows)
    for key, value in [("n", 1), ("m", 2), ("m", True)]:
        with pytest.raises(ValueError, match="catalog"):
            verilog.check_record({**record, key: value}, rows)
    for value in (True, -1, 4, 1.0):
        record["columns"]["random"][0] = value
        with pytest.raises(ValueError, match="response column"):
            verilog.check_record(record, rows)
    record["columns"]["random"][0] = 1
    record["columns"]["random"][1] ^= 2
    with pytest.raises(ValueError, match="random, hypothesis 1, probe 1"):
        verilog.check_record(record, rows)


def test_reject_malformed_simulator_output():
    panels = [{"hypotheses": [0, 1], "probes": [0, 1]}]
    assert verilog._decode(panels, "01\n00\n") == [[[0, 0], [1, 0]]]
    for text in ("", "01", "0x\n10", "01\nz0", "01\n0", "01\n00\n11"):
        with pytest.raises(RuntimeError, match="simulator output"):
            verilog._decode(panels, text)


def test_reject_duplicate_json_keys(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"slot": -1, "slot": 1}\n', encoding="utf-8")
    result = subprocess.run(
        [*CLI, str(path)], check=False, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "bad.jsonl:1 Duplicate JSON field" in result.stderr


def test_emit_verilog_without_simulator():
    result = subprocess.run(
        [*CLI, "--verilog", str(MUX)], check=True, capture_output=True, text=True
    )
    assert result.stdout.count("$display") == 11
    assert "xor (w0[6], w0[0], w0[5]);" in result.stdout
    assert "xor (w1[6], w1[0], w1[1]);" in result.stdout


def test_reject_bad_indices_before_invoking_tools():
    panel = fixture()["base"]
    chip = panel["apparatus"]
    fault = panel["hypotheses"][0]
    probe = panel["probes"][0]
    stuck = {"site": 6, "stuck": 0}
    panel["hypotheses"].append(stuck)
    for obj, key, below, above in [
        (chip, "inputs", 0, 33),
        (chip, "out", 5, 15),
        (chip["gates"][0], 1, -1, 6),
        (chip["gates"][1], 2, -1, 7),
        (fault, "site", 5, 15),
        (fault, "pin", -1, 2),
        (fault, "source", -1, 6),
        (stuck, "stuck", -1, 2),
        (probe, "wire", -1, 15),
        (probe, "vector", -1, 64),
        (panel["invert"], 0, -1, 2),
    ]:
        original = obj[key]
        for value in [below, above, True, False, float(original), str(original), None]:
            obj[key] = value
            with pytest.raises(ValueError):
                verilog.to_verilog(panel)
        obj[key] = original
    verilog.to_verilog(panel)


def test_reject_invalid_family_and_gate_syntax():
    family = fixture()
    for value in (-1, 9, True, 1.0):
        with pytest.raises(ValueError, match="slot"):
            verilog.replay_family(dict(family, slot=value))
    panel = family["base"]
    for key in ("invert", "probes", "hypotheses"):
        with pytest.raises(ValueError):
            verilog.to_verilog(dict(panel, **{key: []}))
    with pytest.raises(ValueError):
        verilog.to_verilog(dict(panel, invert=[0]))
    panel["hypotheses"][0]["stuck"] = 0
    with pytest.raises(ValueError):
        verilog.to_verilog(panel)
    del panel["hypotheses"][0]["stuck"]
    for value in [[], "XOR", 'xor; $display("extra");', None]:
        panel["apparatus"]["gates"][0][0] = value
        with pytest.raises(ValueError, match="gate"):
            verilog.to_verilog(panel)
