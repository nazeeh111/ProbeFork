"""Audit public histories, source alignment and exact effects in the released catalogs."""

from copy import deepcopy
from fractions import Fraction as F
import gzip
import json
from pathlib import Path

import pytest

from experiments.disclosure import analyze, evaluate
from tools.disclosurecheck import controls, menus

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/disclosure"


def test_primary_and_damage_to_public_record():
    cohort = next(menus.design())
    menu = next(menus.read(cohort))
    with gzip.open(FOLDER / "paths/optics.jsonl.gz", "rt") as archive:
        start, a, b = (json.loads(next(archive)) for _ in range(3))
    assert start["protocol"] == evaluate.PLAN
    assert controls.small() == 800
    assert len(controls.faults(menu, [a, b])) == 9
    live = next(evaluate.menus("optics"))
    assert all(evaluate.evaluate(live, h) == old for h, old in ((3, a), (4, b)))
    for field in ("tests", "unique", "won"):
        bad = deepcopy(a)
        bad["scores"]["known"][field] += 1
        with pytest.raises(ValueError, match="from paths"):
            analyze.summarize_path(bad, "known")


def test_ordered_weights_purchase_costs_and_evidence():
    evaluate.plan()
    report = json.loads((FOLDER / "summary.json").read_text(encoding="utf8"))
    assert report["protocol"] == evaluate.PLAN
    assert set(report["paths"]) == set(evaluate.COUNTS)
    assert sum(evaluate.COUNTS.values()) == 5424
    assert len(report["populations"]) == 26
    for name, expected in report["paths"].items():
        assert evaluate.digest(FOLDER / "paths" / f"{name}.jsonl.gz") == expected
    assert list(analyze.table(report)) == (FOLDER / "summary.tsv").read_text().splitlines()
    for line in report["populations"]:
        data = line["values"]
        assert ("pointwise_95" in line) == ((line["cohort"], line["budget"]) == analyze.STUDY)
        for score in data.values():
            assert F(score["success"]) == F(score["unique"]) + F(score["ambiguity"])
            assert 0 <= F(score["cost"]) <= line["budget"]
        for a, b in analyze.STEPS:
            step = line["differences"][b+"-"+a]
            assert F(data[b]["success"]) - F(data[a]["success"]) == F(step["rate"])
            assert 0 <= F(step["rate"]) <= F(step["improved"])
            assert F(step["improved"]) + F(step["cost_only"]) <= 1
        if line["cohort"] in evaluate.CENSUS:
            assert line["differences"]["known-counts"]["improved"] == "1"
            assert line["differences"]["mask-raw"]["improved"] == "0"
    _, groups = analyze.read(FOLDER, "optics")
    for h, expected in ((3, [5707, 5768, 5781, 5785]), (4, [9654, 9759, 9767, 9772])):
        group = groups[h]
        summary = analyze.means(group, 320)
        assert [F(summary[v]["success"])*10240 for v in analyze.VIEWS] == expected
        assert summary == report["populations"][h-3]["values"]
        assert analyze.means(analyze.contrasts(group), 320) == report["populations"][h-3]["differences"]


def test_public_replay_across_settings():
    # Both arms can give this prefix. The live counts reveal the arm before
    # the last purchase, although the informative mask cannot distinguish it.
    from probefork import BlindEpisode, blind_action

    item = next(evaluate.menus("optics"))
    for view in ("mask", "raw", "counts", "known"):
        states = []
        for setting, t in enumerate(item.tables):
            row = next(i for i in range(t.n) if t.read(i, 4) == t.read(i, 1) == 1)
            env = BlindEpisode(*item.tables, setting, row, 3, view=view)
            assert env.step(4) is None and env.step(1) is None
            states.append(env.observe())
        a, b = states
        assert (a == b) == (view in ("mask", "raw"))
        if view == "counts":
            assert a.possible == (True, False) and b.possible == (False, True)
            assert blind_action(a) == 5 and blind_action(b) in (0, 2, 6)
            assert a.messages[-1][10:12] == (2, 3) and b.messages[-1][10:12] == (3, 2)
        else:
            assert a.messages[-1] == b.messages[-1] or view == "known"


def test_resampled_intervals_on_whole_systems():
    pytest.importorskip("numpy", minversion="2")
    report = json.loads((FOLDER / "summary.json").read_text(encoding="utf8"))
    groups = analyze.read(FOLDER, "optics")[1]
    assert analyze.intervals(groups[3]) == report["populations"][0]["pointwise_95"]
