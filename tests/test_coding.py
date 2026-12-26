"""Exact completion counts and minimum simultaneous codes on real response tables."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from probefork import (
    BatchDecoder, BatchMargins, Clarification, EnumerationLimit, Oracle,
    clarification_panels, clarification_tables, enumerate_supports,
)
from probefork.__main__ import play
from tools.batchcheck.scalar import rows
from tools.codecheck.audit import check_tree, support
from tools.optical_replay import replay
from tools.verilog_replay import _simulate

ROOT = Path(__file__).resolve().parents[1]
MASKS = (
    0x3C69CB07, 0x3C96CB07, 0x5A69AD07, 0x5A96AD07,
    0x69699E07, 0x69969E07, 0x96699E07, 0x96969E07,
)


@pytest.mark.parametrize("h", [3, 4, 5, 6])
def test_narrow_seed_parity_lift(h):
    for b in range(1, h//2 + 1):
        tables = clarification_tables(h, group=b, compact=True)
        for d, table in enumerate(tables):
            assert table.m == h + 2 and table.n == 1 << (h+1)
            assert support(table) == sum(1 << x for x in rows(h-b, b, d))
            assert Oracle(table).value(h).solved == (4-d) << (h-3)
        assert len({BatchMargins.collect(t, h, resolution=b-1)[0] for t in tables}) == 1
    with pytest.raises(ValueError):
        clarification_tables(h, compact=True, limit=(1 << (h+1))-1)
    with pytest.raises(ValueError):
        clarification_tables(h, compact=1)

def test_real_gratings_and_coded_readout():
    tables = clarification_tables(compact=True)
    for p, t in zip(clarification_panels(compact=True), tables, strict=True):
        assert p.compile() == t
        assert tuple(map(tuple, replay(p.as_dict()))) == t.rows()
    episode = play(clarification_panels(compact=True)[1], "coded", 3, 10)
    assert episode["history"] == ((0, 0), (2, 1), (1, 1))
    assert episode["report"]["candidates"] == (10,)
    assert episode["result"]["reward"] == 1


@pytest.mark.skipif(not all(shutil.which(s) for s in ("iverilog", "vvp")), reason="needs Icarus")
def test_compact_verilog():
    devices = clarification_panels(compact=True, device="circuit")
    data = [p.as_dict() for p in devices]
    assert tuple(tuple(map(tuple, rows)) for rows in _simulate(data)) == tuple(
        t.rows() for t in clarification_tables(compact=True))


def test_supports_and_exhaustive_code():
    m, b = BatchMargins.collect(clarification_tables(compact=True)[0], 3, resolution=0)
    model = Clarification(m)
    assert len(b) == 9
    assert model.family.supports == MASKS
    assert len(set(model.openings)) == 7 and len(model.representatives) == 7
    tables = model.family.tables()
    assert tuple(map(support, tables)) == MASKS
    assert all(BatchMargins.collect(t, 3, resolution=0)[0] == m for t in tables)
    counts = tuple(Oracle(t).value(3).solved for t in tables)
    assert counts == (4, 4, 4, 4, 2, 3, 3, 4)
    # Generate every possible partition of these instruments by one local bit.
    # Use complete histograms as keys, independently of the zero-cell method.
    partitions = set()
    for batch in combinations(range(5), 3):
        keys = [Counter(tuple(r[j] for j in batch) for r in t.rows()) for t in tables]
        for i in range(1, 256, 2):
            partition = tuple((i >> j) & 1 for j in range(8))
            if all(keys[a] != keys[b] or partition[a] == partition[b]
                   for a, b in combinations(range(8), 2)):
                partitions.add(partition)
    assert len(partitions) == 6  # includes the constant function
    for q in combinations(partitions, 3):
        assert any(counts[i] != counts[j] and all(x[i] == x[j] for x in q)
                   for i, j in combinations(range(8), 2))

    for task in ("count", "value", "openings", "policy", "joint"):
        code = model.solve(task)
        assert len(code.questions) == 4
        for t in tables:
            reply = code.read(code.send(t))
            exact = Oracle(t)
            if task in ("policy", "joint"):
                v = exact.value(3)
                assert check_tree(t, reply) == (v.solved, -v.neg_cost)
                with pytest.raises(ValueError):
                    reply.choose(((5, 1),))
            else:
                with pytest.raises(ValueError):
                    reply.choose()
            if task in ("count", "joint"):
                assert reply.count == exact.value(3).solved
            if task in ("openings", "joint"):
                assert reply.openings == exact.q(3)
            if task in ("value", "joint"):
                assert reply.value == exact.value(3)
        for msg in ([], (), (True, 0, 0, 1), (0, 0, 0, 2), (1, 1, 1, 1)):
            with pytest.raises(ValueError):
                code.read(msg)
    with pytest.raises(ValueError):
        model.solve("guess")
    with pytest.raises(EnumerationLimit):
        model.solve(limit=1)
    with pytest.raises(EnumerationLimit):
        enumerate_supports(m, limit=model.family.work-1)
    assert enumerate_supports(m, limit=model.family.work).supports == MASKS

def test_global_consistency_check():
    # Every alleged triangle in this report is possible in isolation.
    # Among C(16,5) distinct word sets just two give the pair counts.
    m = BatchMargins(4, 3, ((2, 1, 1, 1),)*5 + ((1, 2, 2, 0),), (((5,),),)*4, 0)
    assert not BatchDecoder(m).questions
    actual = []
    for support_words in combinations(range(16), 5):
        for (i, j), grid in zip(combinations(range(4), 2), m.faces, strict=True):
            readings = [((x >> i) & 1) + 2*((x >> j) & 1) for x in support_words]
            if tuple(readings.count(v) for v in range(4)) != grid:
                break
        else:
            actual.append(support_words)
            assert any(len({x & ~(1 << i) for x in support_words}) < 5 for i in range(4))
    assert actual == [(0, 4, 7, 9, 10), (0, 5, 6, 8, 11)]
    assert enumerate_supports(m).supports == ()
    with pytest.raises(ValueError, match="no globally compatible"):
        Clarification(m)
    for bad in (0, False, -10):
        with pytest.raises(ValueError):
            enumerate_supports(m, limit=bad)


def test_six_test_report_and_optimal_messages():
    tables = clarification_tables()
    m, b = BatchMargins.collect(tables[0], 3, resolution=0)
    model = Clarification(m)
    assert len(model.family.supports) == 699
    assert len(model.representatives) == 633
    assert len(b) == 16
    assert len({v.solved for v in model.values}) == 3
    for task in ("policy", "joint"):
        code = model.solve(task)
        assert len(code.questions) == 5
        for t in tables:
            v = Oracle(t).value(3)
            assert check_tree(t, code.read(code.send(t))) == (v.solved, -v.neg_cost)

def test_cli_audits_global_support_on_public_panel(tmp_path):
    def run(*args, ok=True):
        reply = subprocess.run(
            [sys.executable, "-BS", "-m", "probefork", *args],
            cwd=ROOT, capture_output=True, text=True, check=ok,
        )
        if ok:
            return json.loads(reply.stdout)
        assert reply.returncode == 2 and "Traceback" not in reply.stderr
        return reply.stderr

    panel = tmp_path / "compact.json"
    panel.write_text(json.dumps(run("clarify", "--compact", "--panel", "1")), encoding="utf-8")
    report = run("bits", panel, "--supports")
    assert report["minimum_bits"] == 4
    assert report["supports_hex"] == [hex(k) for k in MASKS]
    assert report["possible_counts"] == [2, 3, 4]
    assert report["decoded"]["count"] == 3
    assert "exceeded" in run("bits", panel, "--limit", "1", ok=False)
    assert "settings" in run("clarify", "--compact", "--panel", "5", ok=False)
