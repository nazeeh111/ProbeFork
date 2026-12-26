"""Measure real responses with no candidate identities in the experiment selector."""

from dataclasses import fields, replace
from itertools import combinations, product
from random import Random
import shutil

import pytest

from probefork import (
    BatchDecoder, BatchMargins, Oracle, Table, clarification_panels, clarification_tables,
)
from probefork.__main__ import play
from probefork.realize import seed
from tools.batchcheck.threshold import CHOICES, panel as words
from tools.batchcheck.width import PAIR, TRIPLE, lift, one_spare
from tools.optical_replay import replay
from tools.verilog_replay import _simulate


def table(rows, width):
    return Table(len(rows), tuple(sum((x >> t & 1) << i for i, x in enumerate(rows))
                                  for t in range(width)))


def compare(t, h, r):
    actual = Oracle(t)
    report, bits = BatchMargins.collect(t, h, resolution=r)
    decoder = BatchDecoder(report)
    policy = decoder.policy(bits)
    assert policy.value() == actual.value(h)
    assert tuple(policy.q().values()) == actual.q(h)
    assert sum(decoder.bit_widths) == len(bits)
    width = 0 if r == h-1 or t.m == h else 1 if r >= h//2 or t.m == h+1 else 2
    assert max(decoder.bit_widths, default=0) <= width
    low, high = decoder.bounds()
    assert all(low[j] <= q <= high[j] for j, q in policy.q().items())
    if t.m <= h+1:
        assert low == high
    return report, bits, policy


@pytest.mark.parametrize("h", (3, 4, 5))
def test_four_way_examples(h):
    for small in range(1, h//2+1):
        actual = clarification_tables(h, group=small)
        assert actual == tuple(table(words(h, k, small), h+3) for k in CHOICES)
        for r in range(h):
            replies = [compare(t, h, r) for t in actual]
            assert (len({z[0] for z in replies}) == 1) == (r < small)
            if r < small:
                assert len({z[1] for z in replies}) == 4
            for i, (_, _, policy) in enumerate(replies):
                assert policy.value().solved == (4, 2, 3, 4)[i] << (h-3)


def test_width_controls_and_counterexamples():
    for h in (3, 4):
        for family in (PAIR, TRIPLE):
            menus = [table(lift(mask, h), h+2) for mask in family]
            summaries = [compare(t, h, 0)[0] for t in menus]
            assert all(s == summaries[0] for s in summaries)
        arms = [table(one_spare(h, i), h+1) for i in range(2)]
        for r in range(h-1):
            (x, b, _), (y, c, _) = (compare(t, h, r) for t in arms)
            assert x == y and b != c


def test_summary_policy_all_histories_and_raw_readers():
    rng = Random(31902)
    for m, h in ((3, 3), (4, 3), (5, 3), (5, 4), (6, 4)):
        t = table(rng.sample(range(1 << m), 1 << (m-1)), m)
        oracle = Oracle(t)
        for r in range(h):
            _, _, controller = compare(t, h, r)
            for i in range(h):
                for axes in combinations(range(m), i):
                    for result in product((0, 1), repeat=i):
                        path = tuple(zip(axes, result, strict=True))
                        live = t.full
                        for j, b in path:
                            live &= t.columns[j] if b else ~t.columns[j]
                        if not live:
                            with pytest.raises(ValueError):
                                controller.value(path)
                            continue
                        assert controller.value(path) == oracle.value(h-i, live)
                        assert controller.choose(iter(path)) == oracle.choose(h-i, live)
                        assert controller.q(path) == {z: v for z, v in enumerate(oracle.q(h-i, live))
                                                      if z not in axes}


def test_physical_clarification_and_actual_episode():
    panels = clarification_panels(device="grating")
    tests = clarification_tables()
    assert [tuple(map(tuple, replay(p.as_dict()))) for p in panels] == [t.rows() for t in tests]
    ref = panels[0].as_dict()
    for i, p in enumerate(panels):
        values = p.as_dict()
        assert ref["apparatus"] == values["apparatus"] and ref["hypotheses"] == values["hypotheses"]
        other = [(x, y) for x, y in zip(ref["probes"], values["probes"], strict=True) if x != y]
        assert len(other) == int(i != 0)
    for row in (0, 8, 17, 21, 22, 23):
        assert play(panels[0], "batch", 3, row) == play(panels[0], "oracle", 3, row)


@pytest.mark.skipif(not all(shutil.which(k) for k in ("iverilog", "vvp")), reason="needs Icarus")
def test_verilog_clarification():
    data = [p.as_dict() for p in clarification_panels(device="circuit")]
    assert tuple(tuple(map(tuple, rows)) for rows in _simulate(data)) == tuple(
        t.rows() for t in clarification_tables())


def test_invalid_messages_and_terminal_information_boundary():
    menu = seed("fixed-opening")[0]
    initial, bits = BatchMargins.collect(menu, 3)
    assert set(f.name for f in fields(initial)) == {"budget", "width", "faces", "hits", "resolution"}
    d = BatchDecoder(initial)
    for bad in ([*bits], bits[1:], (False,)+bits[1:], (2,)+bits[1:]):
        with pytest.raises(ValueError):
            d.policy(bad)
    p = d.policy(bits)
    assert p.choose(iter(((0, 0),))) == p.choose(((0, 0),)) == 7
    for bad in [replace(initial, faces=initial.faces[:-1]), replace(initial, hits=initial.hits[1:]),
                replace(initial, resolution=True), replace(initial, hits=(((-1,),),)+initial.hits[1:])]:
        with pytest.raises(ValueError):
            BatchDecoder(bad)
    for bad in (False, -1, 3):
        with pytest.raises(ValueError):
            BatchMargins.collect(menu, 3, resolution=bad)
    with pytest.raises(ValueError):
        BatchMargins.collect(Table(2, (0, 0, 0)), 3)
    with pytest.raises(ValueError):
        clarification_tables(4096)
    with pytest.raises(ValueError):
        clarification_panels(3, device="unknown")
    full = table(range(8), 3)
    _, bits, controller = compare(full, 3, 0)
    assert not bits and controller.choose(((0, 0), (1, 0), (2, 0))) is None
