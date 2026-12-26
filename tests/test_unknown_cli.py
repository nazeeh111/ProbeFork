"""A supplied pair should begin with its calibration hidden."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    cmd = [sys.executable, "-BS", "-m", "probefork", "unknown", "examples/circuit/mux.json"]
    return json.loads(subprocess.check_output(cmd+list(args), cwd=ROOT))


def test_pair_default_withholds_calibration():
    blind = run()
    assert blind == run("--bits", "0")
    assert blind["settings"] == [0, 1]
    assert blind["totals"]["joint"]["solved"] == 12
    shown = run("--bits", "1")
    assert shown["settings"] == [0]
    assert shown["totals"]["joint"]["solved"] == 16
    assert shown["worlds"] == blind["worlds"] == 24


def test_packaged_controller_separates_the_reader_and_policy():
    for plan in ("learned", "verified"):
        results = [run("--plan", plan, "--target", kind)
                   for kind in ("specimen", "joint", "assisted")]
        assert [r["target"] for r in results] == ["specimen", "joint", "assisted"]
        for r in results:
            assert r["result"]["valid"]
            assert r["history"] == results[0]["history"]
            assert r["utility"] == dict(seed=26001, settings_limit=2, sign_valid=True,
                                        thresholded=plan == "verified")
        if plan == "verified":
            assert results[0]["history"] == run("--plan", "specimen")["history"]


def test_no_certification_outside_the_learned_domain():
    cmd = [sys.executable, "-BS", "-m", "probefork", "unknown", "--plan"]
    denied = subprocess.run(cmd+["verified"], cwd=ROOT, text=True, capture_output=True)
    assert denied.returncode == 2 and not denied.stdout
    assert "unverified rule for 3 settings" in denied.stderr and "(3, 2)" in denied.stderr
    # Smooth extrapolation has no promise of optimality or even correct signs.
    extrapolation = json.loads(subprocess.check_output(cmd+["learned"], cwd=ROOT))
    assert not extrapolation["utility"]["sign_valid"]
    assert not extrapolation["utility"]["thresholded"]
    verified = json.loads(subprocess.check_output(cmd+["verified", "--bits", "2"], cwd=ROOT))
    assert verified["utility"]["sign_valid"] and verified["result"]["valid"]


def test_supplied_pair_budgets_include_no_readings_and_deep_designs():
    at_start = run("--budget", "0")
    assert at_start["history"] == [] and at_start["result"]["valid"]
    for budget in (2, 6):
        played = run("--budget", str(budget), "--plan", "verified")
        assert played["result"]["valid"] and len(played["history"]) <= budget
        assert len(played["history"]) > 0
    cmd = [sys.executable, "-BS", "-m", "probefork", "unknown"]
    for invalid in (["examples/circuit/mux.json", "--budget", "-1"], ["--budget", "2"],
                    ["--budget", "8"]):
        status = subprocess.run(cmd+invalid, cwd=ROOT, text=True, capture_output=True)
        assert status.returncode == 2 and "budget" in status.stderr and not status.stdout
