"""Exercise the independent context checker without production training or compiled kernels."""

import json
from pathlib import Path
from random import Random

import pytest

from tools import check_contexts as audit

ROOT = Path(__file__).resolve().parents[1]


def first():
    """The first train3 design. Reconstruct its physical chip, retaining the observed stimuli."""
    from probefork.domains.circuit import bank

    physical = bank(Random(51_000_005), 16)
    arms = {
        name: [{"vector": x, "wire": 41}, 1]
        for name, x in (("left", 191), ("right", 93), ("control", 13))
    }
    contexts = {}
    for key, stimulus, invert, observed in (("split", 148, 0, 63858), ("shared", 101, 1, 40630)):
        panel = {
            "domain": "circuit",
            "apparatus": physical["apparatus"],
            "hypotheses": physical["hypotheses"],
            "probes": [{"wire": 43, "vector": v} for v in (stimulus, 104, 127, 249, 80, 130)],
            "invert": [invert, 0, 1, 1, 0, 1],
        }
        base = [observed, 38580, 62889, 37786, 29793, 24766]
        columns = {"base": base}
        for arm, value in (("left", 45519), ("right", 50155), ("control", 31868)):
            columns[arm] = base[:3] + [value] + base[3:]
        contexts[key] = {
            "columns": columns,
            "family": {"base": panel, "arms": arms, "slot": 3},
            "invariants": {k: audit.invariant(v) for k, v in columns.items()},
        }
    return {
        "id": "train3-00000",
        "seed": 51_000_005,
        "budget": 3,
        "m": 6,
        "n": 16,
        "slot": 3,
        "system": "bbf707a825e030b667db0e51a123813e584d2adf54fc00a36a1c39cf0f67dcae",
        "changed": 0,
        "contexts": contexts,
        "config": "3284932b40c5b54b7f8a4d95eac5d9741f9b735f9eb7ba8c2a977a5c510d4b8b",
        "search": {"banks": 6, "disjoint": 1, "eligible": 191, "matching": 1, "proposed": 13},
    }


def test_paired_design_and_duplicate_control():
    row = first()
    key, tables, gap = audit.validate_design(row)
    assert key == row["system"] and gap > 0 and len(tables) == 8
    before = row["contexts"]["split"]["columns"]["base"][0]
    after = row["contexts"]["shared"]["columns"]["base"][0]
    assert before != after and before.bit_count() == after.bit_count()
    assert audit.pairwise_shift(row)
    rejected = ROOT / "results/contexts/diagnostics/rejected-51003290.json"
    with pytest.raises(ValueError, match="duplicate or complementary test in control"):
        audit.validate_design(json.loads(rejected.read_text()))


def test_balanced_replacement_needs_an_orientation_check():
    """Complementing just one 8:8 substitution preserves all counts and fingerprints."""
    from probefork.domains.circuit import bank

    chip = bank(Random(51_000_103), 16)
    row = {
        "n": 16,
        "m": 6,
        "slot": 5,
        "changed": 3,
        "budget": 3,
        "contexts": {},
        "system": "ef41ce2ec848058fb50e90974634fd4690ba5f335a08e40b13f8c10473c9e3c4",
    }
    taps = {
        k: [{"vector": v, "wire": 42}, 1]
        for k, v in (("left", 242), ("right", 130), ("control", 209))
    }
    for name, stimulus, flip, value in (("split", 107, 0, 28197), ("shared", 24, 1, 15125)):
        panel = {
            "domain": "circuit",
            "apparatus": chip["apparatus"],
            "hypotheses": chip["hypotheses"],
            "probes": [{"wire": 43, "vector": v} for v in (106, 0, 187, stimulus, 48, 67)],
            "invert": [1, 0, 0, flip, 0, 1],
        }
        base = [11829, 12885, 48536, value, 50570, 37050]
        columns = {"base": base}
        for key, tap in (("left", 820), ("right", 2582), ("control", 18949)):
            columns[key] = base[:5] + [tap, base[5]]
        row["contexts"][name] = {
            "columns": columns,
            "family": {"base": panel, "arms": taps, "slot": 5},
            "invariants": {k: audit.invariant(v) for k, v in columns.items()},
        }
    audit.validate_design(row)
    altered = row["contexts"]["shared"]
    altered["family"]["base"]["invert"][3] ^= 1
    for arm, cols in altered["columns"].items():
        before = audit.solve(cols, 3)
        cols[3] ^= 65535
        assert cols[3].bit_count() == 8 and audit.solve(cols, 3) == before
        assert audit.invariant(cols) == altered["invariants"][arm]
    with pytest.raises(ValueError, match="polarity"):
        audit.validate_design(row)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("swap", "common optimum"),
        ("stage", "changed stimulus"),
        ("slot", "slot"),
        ("hash", "fingerprint"),
        ("bits", "observations"),
        ("horizon", "common optimum"),
    ],
)
def test_adversarial_contexts(change, reason):
    row = first()
    if change == "swap":
        v = row["contexts"]
        v["shared"], v["split"] = v["split"], v["shared"]
    elif change == "stage":
        row["changed"] = 1
    elif change == "slot":
        row["slot"] = 0
    elif change == "hash":
        row["system"] = "0" * 64
    elif change == "bits":
        table = row["contexts"]["shared"]
        table["columns"]["left"][0] ^= 1
        table["invariants"]["left"] = audit.invariant(table["columns"]["left"])
    else:
        row["budget"] = 4
    with pytest.raises(ValueError, match=reason):
        audit.validate_design(row)


def test_optical_family_and_physical_replay():
    row = next(audit.records(ROOT / "results/datasets/stress-optics.jsonl.gz"))
    assert audit.validate_design(row, True)[2] > 0
    row["family"]["arms"]["left"][1] ^= 1
    with pytest.raises(ValueError):
        audit.validate_design(row, True)


def test_prefix_never_substitutes_for_complete_library(tmp_path, monkeypatch):
    row = first()
    folder = tmp_path / "data"
    folder.mkdir()
    target = folder / "train3.partial"
    target.write_bytes(audit.encode(row) + b'\n{"seed":')
    monkeypatch.setattr(audit, "exclusions", lambda _: (set(), set(), [], []))
    _, brief = audit.datasets(tmp_path, tmp_path, 10)
    assert brief["train3"]["records"] == 1
    with pytest.raises(FileNotFoundError):
        audit.datasets(tmp_path, tmp_path)
    monkeypatch.setattr(audit, "exclusions", lambda _: ({row["system"]}, set(), [], []))
    with pytest.raises(ValueError, match="collision"):
        audit.datasets(tmp_path, tmp_path, 1)
    monkeypatch.setattr(
        audit,
        "exclusions",
        lambda _: (set(), {row["contexts"]["shared"]["invariants"]["control"]}, [], []),
    )
    with pytest.raises(ValueError, match="collision"):
        audit.datasets(tmp_path, tmp_path, 1)


def test_screening_and_tied_openings():
    row = first()
    audit.screens(row, audit.CHIPS["train3"], None, 0, False)
    with pytest.raises(ValueError, match="seed"):
        audit.screens(row, audit.CHIPS["train3"], row, 1, False)
    row["search"]["banks"] -= 1
    with pytest.raises(ValueError, match="screening"):
        audit.screens(row, audit.CHIPS["train3"], None, 0, False)
    assert audit.gap([[6, 6, 6, 1], [7, 1, 7, 7]]) == 0
    assert audit.gap([[6, 6, 1, 1], [7, 1, 7, 7]]) == 5
    assert audit.orientation(0xFF00) != audit.orientation(0x00FF)


@pytest.fixture
def numeric(monkeypatch):
    np = pytest.importorskip("numpy", minversion="2.0")
    monkeypatch.setattr(audit, "np", np, raising=False)
    return np


def test_stream_identity_and_horizon_schedule(numeric):
    np = numeric
    draws = list(audit.schedule(101, 2, steps=8))
    assert [d[2] for d in draws] == [3, 4] * 4
    assert draws[-1][-1] == "551775b06efef86b0240aaac01992c44364e5e27c6d870d65591da219ca2a2bf"
    for _, truth, h, z, _ in draws:
        np.testing.assert_array_equal(truth[::2], truth[1::2])
        assert z.shape == (h, 96, 7)
        assert not np.any((z[:, ::2] == z[:, 1::2]).all(-1))


def test_trajectory_leak_and_cost(numeric):
    np = numeric
    cols = (0xAAAA, 0xCCCC, 0xF0F0, 0xFF00)
    cells, q, cost, fixed, _, paths = audit.controls(cols, 4)
    assert q[0] == fixed == 16 and cost[0] == 64
    rows = np.asarray([cols], np.uint32)
    paths = paths[:, None].copy()
    won, live = audit.replay(rows, paths)
    assert won.all() and live[0, 0].tolist() == cells
    paths[0, 0, 1, 0] = 1
    with pytest.raises(ValueError, match="truth"):
        audit.replay(rows, paths)


def test_factorial_contrasts_and_stratified_bootstrap(numeric):
    np = numeric
    groups = {k: [j] for j, k in enumerate(audit.LEARNED)}
    a = np.array([[0.5, 0.25], [0, 0.5], [0.25, 0], [0.75, 0.25], [0, 0], [0, 0]])
    effects = audit.contrasts(a, groups)
    np.testing.assert_array_equal(effects["population"], [[-0.25, 0.25]])
    np.testing.assert_array_equal(effects["interaction"], [[1.0, 0.0]])
    pieces = [np.array([[0.5, 0], [0.25, 0.75], [0, 1]]), np.array([[1], [0], [1.0]])]
    score = audit.estimate(pieces, draws=200, seed=53)
    rng = np.random.default_rng(53)
    seeds = rng.integers(3, size=(200, 3))
    direct = np.zeros(200)
    for part in pieces:
        width = part.shape[1]
        sample = rng.integers(width, size=(200, width))
        direct += part[seeds[:, :, None], sample[:, None, :]].mean((1, 2)) / 2
    np.testing.assert_allclose([score["lo"], score["hi"]], np.quantile(direct, [0.025, 0.975]))
    assert score["systems"] == 3 and score["seeds"] == 3
    with pytest.raises(ValueError):
        audit.estimate([pieces[0], pieces[1][:2]])


def test_table_rejects_duplicate_and_tampered_rows(tmp_path):
    p = tmp_path / "report.csv"
    expected = {("population",): {"estimate": 0.125}}
    for text in ["", "population,.125\npopulation,.125\n", "population,.375\n"]:
        p.write_text("contrast,estimate\n" + text)
        with pytest.raises(ValueError):
            audit.compare_csv(p, ["contrast"], expected)


def test_per_arm_optima_cannot_be_replaced_by_equal_total(monkeypatch):
    row = first()
    # Both populations attain 12 certified rows in total, but the two
    # arms change from 7+5 to 6+6. A check on the sum alone misses this.
    values = iter([[7, 7, 0], [5, 0, 5], [6, 6, 0], [6, 6, 0]])
    monkeypatch.setattr(audit, "solve", lambda *_: (next(values), None))
    with pytest.raises(ValueError, match="refined optima changed"):
        audit.validate_design(row)


def test_schedule_integrity(numeric):
    draws = list(audit.schedule(101, 512, steps=2))
    config = {"steps": 2, "method": "standard"}
    rows = [{"config": config}]
    for t, draw in enumerate(draws, 1):
        rows.append(
            {
                "step": t,
                "episodes": t * 96,
                "window": 1,
                "exposure": draw[-1],
                "trace": "a" * 64,
                "grad": "b" * 64,
                "loss": 0.3,
                "grad_norm": 0.2,
                "adv_ms": 0.01,
                "reward": 0.5,
                "tests": 3,
                "wall_s": 1,
                "cpu_s": 0.1,
                "entropy": 1,
            }
        )
    audit.check_log(rows, config, draws)
    rows[2]["exposure"] = rows[1]["exposure"]
    with pytest.raises(ValueError, match="exposure"):
        audit.check_log(rows, config, draws)


def test_paired_arms_have_identical_restricted_root_features(numeric):
    np = numeric
    for case in first()["contexts"].values():
        x, y = [audit.features(tuple(case["columns"][arm]), 65535, 3) for arm in audit.ARMS]
        assert np.array_equal(x[:, :20], y[:, :20])
        assert np.array_equal(x[:, 32:], y[:, 32:])
