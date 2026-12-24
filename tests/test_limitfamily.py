"""Succinct first-deadline examples. No enumeration of asymptotic optima."""

from random import Random

import pytest

from tools.limitfamily.__main__ import examples, replay
from tools.limitfamily.check import exhaustive, formula_checks
from tools.limitfamily.device import Design


def test_colliding_correction_groups_on_small_population():
    sample = exhaustive(2, 3)
    assert sample["rows"] == 2912 and sample["left"] == 784 and sample["right"] == 720
    assert formula_checks(3)["signals"] == 512


def test_rare_corrections_and_path_validation():
    case = Design(3)
    totals = case.counts()
    assert totals["order"] == 162 and totals["budget"] == 163 and totals["width"] == 6887
    assert sum(totals["rows_by_kind"].values()) == totals["rows"]
    assert totals["rows"] < case.proposals
    marker, toggled, collision = examples(case, Random(17))
    for item in (marker, toggled, collision):
        rec = replay(case, item)
        assert min(rec[arm]["survivors"] for arm in ("left", "right")) >= 2
    for j in range(case.width):
        assert (case.read(toggled, "left", j) != case.read(toggled, "right", j)) == (j == case.e)
    path = case.trace(marker, "left")
    with pytest.raises(ValueError):
        case.terminal("left", path[:-1])
    with pytest.raises(ValueError):
        case.terminal("left", path[::-1])
    with pytest.raises(ValueError):
        case.row(case.proposals)
    with pytest.raises(ValueError):
        case.read(marker, "left", -1)
    with pytest.raises(ValueError):
        Design(9)
