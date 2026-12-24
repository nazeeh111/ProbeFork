"""Bind training and deployment to independent recomputations in the release."""

from collections import defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def records(path, name):
    with (path / "tables" / (name + ".csv")).open(newline="", encoding="utf8") as src:
        return list(csv.DictReader(src))


def saved(study):
    folder = RESULTS / study
    info = json.loads((folder / "evaluation.json").read_bytes())
    decision = json.loads((folder / "tables/decision.json").read_bytes())
    protocol = ROOT / "experiments" / study / "PROTOCOL.md"
    assert digest(protocol) == decision["protocol"] == info["protocol"]
    return folder, info, decision


def test_three_arms_same_exposures_and_all_released_fit_hashes():
    folder, info, decision = saved("incidence")
    reference = json.loads((ROOT / "tools/incidencecheck/evidence.json").read_bytes())
    assert decision["positive"] == {"initial": True, "own": False, "pooled": False}
    assert digest(folder / "evaluation.json") == reference["evaluation"]
    assert digest(folder / "tables/training.csv") == info["training"]
    train = records(folder, "training")
    assert len(train) == reference["training"]["fits"] == 48
    groups = defaultdict(dict)
    for r in train:
        f = folder / "weights" / f"{r['method']}-{r['seed']}.jsonl"
        header, *hist = map(json.loads, f.read_text(encoding="utf8").splitlines())
        cfg = header["config"]
        assert (cfg["mode"], cfg["seed"], cfg["protocol"]) == (
            r["method"], int(r["seed"]), info["protocol"]
        )
        assert [h["step"] for h in hist] == list(range(1, cfg["steps"]+1))
        end = hist[-1]
        assert end["step"] == len(hist) == int(r["steps"]) == 384
        assert end["weights"] == digest(f.with_suffix(".safetensors")) == r["weights"]
        assert end["archive"] == digest(f.with_suffix(".npz"))
        assert end["trace"] == r["history"]
        assert end["exposure"] == r["exposure"]
        groups[r["seed"]][r["method"]] = r["exposure"]
    assert len(groups) == 16
    assert all(set(d) == {"own", "paired", "pooled"} and len(set(d.values())) == 1
               for d in groups.values())
    assert sum(int(r["episodes"]) for r in train) == reference["training"]["episodes"] == 1769472
    assert sum(int(r["measured"]) for r in train) == reference["training"]["purchases"] == 6009905
    for key, checksum in info["results"].items():
        assert digest(folder / "deploy" / key) == checksum
    assert sum(t["episodes"] for t in reference["deployments"].values()) == 2826240


def test_incidence_effects_on_actual_purchases():
    pytest.importorskip("numpy", minversion="2")
    from tools.incidencecheck.breakdown import evidence

    data = evidence(RESULTS / "incidence")
    deltas = {}
    for outcome in ("success", "ambiguous", "identified"):
        rows = [data[f"aperture-{h}"][outcome] for h in (3, 4)]
        deltas[outcome] = sum(t["gained"] - t["lost"] for t in rows)
    assert deltas == dict(success=69267, ambiguous=53860, identified=15407)
    assert data["aperture-3"]["identified"]["delta_points"] < 0
    assert data["adder-3"]["success"]["delta_points"] < 0


def test_scale_reconstruction_on_24_graphs_with_exact_rational_weights():
    folder, info, decision = saved("scale")
    assert decision["positive_vs"] == {"smol_init": True, "smol_standard": False}
    assert len(info["weights"]) == 120
    for name, checksum in info["weights"].items():
        assert digest(RESULTS / "weights" / (name.replace(":", "-") + ".safetensors")) == checksum
    assert len(info["cases"]) == len(list((folder / "graphs").glob("*.npz"))) == 24
    assert sum(v["states"] for v in info["cases"].values()) == 164364
    decisions = records(folder, "policies")
    for boundary, n in (("distance", 85724536788), ("union", 79713732888)):
        for arm in ("left", "right"):
            cases = [v for k, v in info["cases"].items()
                     if k.startswith(boundary) and k.endswith(arm)]
            assert len(cases) == 6
            assert sum(v["rows"]*v["occurrences"] for v in cases) == n
            oracle = next(r for r in decisions if r["arm"] == arm
                          and r["boundary"] == boundary and r["policy"] == "oracle")
            assert sum(v["optimal"]*v["occurrences"] for v in cases) == n*F(oracle["solved_exact"])
            cost = 29*n + sum(v["charges"]*v["occurrences"] for v in cases)
            assert cost == n*F(oracle["purchases_exact"])
    per_seed = {(r["seed"], r["policy"]): F(r["solved_exact"]) for r in records(folder, "per_seed")
                if r["boundary"] == "distance" and r["arm"] == "both"}
    for r in records(folder, "contrasts"):
        if r["boundary"] == "distance":
            deltas = [per_seed[str(seed), r["policy"]] - per_seed[str(seed), r["control"]]
                      for seed in decision["seeds"]]
            assert len(deltas) == 12 and deltas == list(map(F, r["by_seed"].split()))
            assert sum(deltas)/len(deltas) == F(r["exact"])
            assert (float(r["lo"]) > 0) == decision["positive_vs"][r["control"]]
