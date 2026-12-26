"""Check transcript counts, physical replay, exact policy scores and invalid claims."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import json
import subprocess
import sys

import pytest

from probefork import DepthChallenge, RetestEpisode, RetestReport, RetestValue, RetestView
from probefork.retest import _decode


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_all_names_including_edge_exceptions(k):
    device = DepthChallenge(k)
    assert [_decode(k, i) for i in range(device.names)] == list(device._rows())


@pytest.mark.parametrize("fresh", (False, True))
def test_counts_against_all_draws(fresh):
    # Independent enumeration over settings, diagonal sites, edges and tags.
    k = 2
    device = DepthChallenge(k)
    table = device.joint_table()
    e = 2*k+1
    for ordinary in [(0, 1), (2, 3), (0, 3, 4), (0, 1, 2, 3, 4), (), (4,)]:
        for r in range(4):
            records = {}
            draws = r if fresh else min(1, r)
            for i in range(table.n):
                for seq in product((0, 1), repeat=draws):
                    for arm in (0, 1):
                        h = tuple((j, table.read(i, j)) for j in ordinary)
                        h += tuple((e, table.read(i, e+(1+arm)*seq[j if fresh else 0]))
                                   for j in range(r))
                        records.setdefault(h, [0, 0])[arm] += 1
            for record, counts in records.items():
                v = RetestView(k, len(record), fresh, record)
                report = v.prove()
                assert report.counts == tuple(counts)
                assert report.denominator == table.n * 2**draws
                if v.equivalent:
                    assert counts[0] == counts[1] and report.verdict == "equivalent"
                else:
                    assert report.verdict == ("A" if not counts[1] else
                                              "B" if not counts[0] else "unresolved")
                assert v.verify(report)


def integrate(v, plan=None):
    """Use the production policy for real purchases, integrating its entire tree."""
    todo = [v]
    totals = [F(), F()]
    identified = variation = F()
    while todo:
        state = todo.pop()
        try:
            report = state.prove()
        except ValueError:
            continue
        i = len(state.history)
        action = state.choose() if plan is None else plan[i] if i < len(plan) else None
        if action is not None:
            assert action in state.available
            todo.extend(replace(state, history=state.history+((action, bit),)) for bit in (0, 1))
            continue
        a, b = (F(x, report.denominator) for x in report.counts)
        totals[0] += a
        totals[1] += b
        if not (a and b):
            identified += (a+b)/2
        variation += abs(a-b)/2
    assert totals == [1, 1]
    return RetestValue(identified, variation)


@pytest.mark.parametrize("k", (2, 3, 4))
def test_two_optima_and_frontier(k):
    for b in range(2*k+3):
        for fresh in (False, True):
            view = RetestView(k, b, fresh)
            best, frontier = view.optima()
            assert best == integrate(view)
            for value, tests in frontier:
                assert value == integrate(view, tests)
            assert frontier[0][0].guessing == best.guessing
            assert frontier[-1][0].identified <= best.identified
            if len(frontier) == 2:
                assert frontier[0][0].identified < frontier[1][0].identified
                assert frontier[0][0].variation > frontier[1][0].variation


def test_large_unenumerated_live_instrument():
    k = 120
    budget = 2*k+2
    ep = RetestEpisode(k, budget, "B", 0, (0, 1)+(0,)*(budget-2))
    view = ep.observe()
    best, frontier = view.optima()
    assert F(199, 100) < best.identified/frontier[1][0].identified < 2
    while (j := view.choose()) is not None:
        view = ep.measure(j)
    proof = view.prove()
    assert proof.verdict == "B" and proof.counts == (0, 2)
    assert ep.submit(proof).reward == 1
    assert len(view.history) == 3*k//2+2


@pytest.mark.parametrize("device", (None, "circuit", "grating"))
def test_physical_readout_and_lucky_guess(device):
    def play(label):
        ep = RetestEpisode(2, 5, label, 0, (0, 1, 0, 1, 0), device=device)
        state = ep.observe()
        while (j := state.choose()) is not None:
            state = ep.measure(j)
        return ep, state

    ep, state = play("B")
    assert state.history == ((5, 0), (5, 1), (0, 0), (3, 0), (1, 0))
    proof = state.prove()
    assert proof == RetestReport("B", (0, 2), 72)
    assert ep.submit(proof).reward == 1
    with pytest.raises(RuntimeError):
        ep.submit(proof)
    ep, state = play("A")
    actual = state.prove()
    assert actual.verdict == "unresolved" and actual.counts == (8, 2)
    missed = ep.submit(replace(actual, verdict="A"))
    assert missed.unjustified and not missed.valid and missed.reward == -1
    with pytest.raises(RuntimeError):
        ep.measure(0)


def test_invalid_stream_and_claims():
    view = RetestView(2, 4)
    report = view.prove()
    for bad in [replace(report, verdict="equivalent"), replace(report, counts=(18, 17)),
                replace(report, denominator=36), replace(report, counts=(18., 18)),
                replace(report, counts=[18, 18]), None, "A"]:
        assert not view.verify(bad)
    for bad in (((0, 1), (0, 1)), ((True, 1),), ((5, False),), ((6, 0),), ((1, 2),)):
        with pytest.raises(ValueError):
            replace(view, history=bad)
    for record in (RetestView(2, 2, False, ((5, 0), (5, 1))),
                   RetestView(2, 3, True, ((4, 1), (5, 1)))):
        with pytest.raises(ValueError):
            record.prove()
        assert not record.verify(report)
    ep = RetestEpisode(2, 5, "A", 1, (1, 0, 0, 0, 0), redraw=False)
    ep.measure(0)
    for j in (0, True, 6):
        with pytest.raises(ValueError):
            ep.measure(j)
    ep.measure(5)
    assert ep.measure(5).history[-2:] == ((5, 1), (5, 1))
    assert ep.submit(ep.observe().prove()).reward == 1
    with pytest.raises(ValueError):
        RetestEpisode(2, 1, "B", 0, (True,))


def test_cli_replays():
    cmd = [sys.executable, "-BS", "-m", "probefork", "retest"]
    reply = json.loads(subprocess.check_output(cmd))
    assert reply["adaptive"] == dict(identified="11/104", variation="7/26", guessing="33/52")
    assert reply["fixed"][0]["identified"] == "7/104"
    assert reply["report"]["counts"] == [0, 2]
    frozen = json.loads(subprocess.check_output(cmd+["--frozen"]))
    assert frozen["adaptive"]["identified"] == "0" and frozen["result"]["spent"] == 0
    assert frozen["report"]["verdict"] == "equivalent"
