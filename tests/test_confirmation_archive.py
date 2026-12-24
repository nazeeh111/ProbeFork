"""Check every released size and paired direction without PyTorch."""

from fractions import Fraction
import json

import pytest

from tools.studychecks import confirmation


def test_exact_followup_and_training_exposures():
    r = confirmation.run(confirmation.FULL)
    saved = (confirmation.ROOT / "results/audit/confirmation-exact.json").read_text("utf8")
    assert json.loads(saved) == r
    assert r["heldout"] == sum(confirmation.WEIGHTS.values()) == 195072
    assert len({v["tests"] for v in r["methods"].values()}) == 3
    a, b = (r["paired_minus"][k] for k in ("together", "rotated"))
    assert Fraction(a["exact_mean"]) == Fraction(-20327, 13655040)
    assert a["signs"] == [26, 0, 38] and b["signs"] == [34, 0, 30]
    assert max(a["leave_one_seed_out_range_pp"]) < 0
    assert min(b["leave_one_seed_out_range_pp"]) > 0
    for row in confirmation.records(confirmation.FULL, "contrasts"):
        assert float(row["lo"]) < 0 < float(row["hi"])


def test_multiply_per_size_before_aggregating():
    rows = confirmation.records(confirmation.FULL, "per_seed")
    expected = confirmation.direct(rows)
    duplicate = next(r for r in rows if r["policy"] == "paired")
    with pytest.raises(ValueError, match="duplicate"):
        confirmation.direct([*rows, duplicate])
    # Exchange two results for one population size. The aggregate rate
    # at this size stays unchanged, but the seed pairing is now invalid.
    picks = [r for r in rows if r["policy"] == "paired" and r["rows"] == "14"]
    a, b = picks[:2]
    assert a["success_fraction"] != b["success_fraction"]
    a["seed"], b["seed"] = b["seed"], a["seed"]
    with pytest.raises(ValueError, match="weighting"):
        confirmation.direct(rows)
    a["seed"], b["seed"] = b["seed"], a["seed"]
    assert confirmation.direct(rows[::-1]) == expected


def test_excluded_seeds_and_original_trace():
    values = json.loads((confirmation.FULL / "preflight/history.json").read_text())
    assert values["protocol"] == confirmation.PROTOCOL
    assert values["excluded_seed"] == 1009
    assert {907, 1009}.isdisjoint(confirmation.SEEDS)
    assert set(values["outcomes"]) == {"together", "paired"}
    for mode, entry in values["outcomes"].items():
        log = confirmation.ROOT / f"results/strict/weights/{mode}-1009.jsonl"
        assert json.loads(log.read_text().splitlines()[-1]) == entry["source"]
        for key, value in entry["source"].items():
            if key not in {"cpu", "wall", "weights"}:
                assert entry["replication"][key] == value
