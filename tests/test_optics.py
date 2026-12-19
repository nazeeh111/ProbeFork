"""Optical physics, independent replay and fixed policy counterexamples."""

import cmath
import json
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from probefork.domains import optics
from tools import optical_replay

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "examples" / "optics"


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def autocorrelation(mask):
    counts = Counter()
    for x, y, w in mask["sites"]:
        for X, Y, W in mask["sites"]:
            counts[x - X, y - Y] += w * W
    return counts


def shape(mask, sign):
    sites = sorted((sign * x, sign * y, w) for x, y, w in mask["sites"])
    u, v, _ = sites[0]
    return [(x - u, y - v, w) for x, y, w in sites]


def test_two_aperture_example():
    setup = {"radius": 2, "period": 4}
    masks = [{"sites": [[0, 0, 1], [x, 0, 1]]} for x in (1, -1)]
    for ref, power, bits in [
        ([0, 0], [2, 2], [0, 0]),
        ([1, 0], [5, 5], [1, 1]),
        ([0, 1], [1, 5], [0, 1]),
        ([0, -1], [5, 1], [1, 0]),
    ]:
        q = {"u": 1, "v": 0, "ref": ref, "cut": 2}
        assert [optics.intensity(setup, h, q) for h in masks] == power
        assert [optics.measure(setup, h, q) for h in masks] == bits
    assert optics.describe(setup, masks[0]) == "...../...../..##./...../....."
    assert optics.describe_probe(setup, q) == "k=(1,0)/4 reference -1i  I > 2.5"


@pytest.mark.parametrize("mode", ["train", "mechanism", "structure"])
@pytest.mark.parametrize("n", [8, 16, 24])
def test_generated_bank(mode, n):
    data = optics.bank(random.Random(100 + n), n, mode)
    assert data == json.loads(json.dumps(optics.bank(random.Random(100 + n), n, mode)))
    setup = data["apparatus"]
    hypotheses = data["hypotheses"]
    assert len(hypotheses) == len({optics.describe(setup, h) for h in hypotheses}) == n
    probes = data["base"] + data["extra"]
    m = len(data["base"])
    assert 0 < m < len(probes) == len(data["bits"])
    assert all(p["ref"] == [0, 0] for p in probes[:m])
    assert all(p["ref"] != [0, 0] for p in probes[m:])
    signatures = defaultdict(list)
    for i, mask in enumerate(hypotheses):
        signs = [w for x, y, w in mask["sites"]]
        if mode == "mechanism":
            assert signs.count(-1) in (1, 2)
        else:
            assert all(w == 1 for w in signs)
        assert len(signs) in ((12,) if mode == "structure" else (6, 7, 8))
        row = [optics.measure(setup, mask, q) for q in probes]
        assert row == [(col >> i) & 1 for col in data["bits"]]
        signatures[tuple(row[:m])].append(i)
        for q in probes[::37]:
            wave = sum(
                w * cmath.exp(-0.5j * math.pi * (q["u"] * x + q["v"] * y))
                for x, y, w in mask["sites"]
            )
            direct = abs(wave + complex(*q["ref"])) ** 2
            assert abs(direct - optics.intensity(setup, mask, q)) < 1e-9
    assert 1 <= n - len(signatures) <= n // 4
    for ids in signatures.values():
        if len(ids) == 1:
            continue
        i, j = ids
        a, b = hypotheses[i], hypotheses[j]
        assert autocorrelation(a) == autocorrelation(b)
        if mode == "structure":
            assert shape(a, 1) not in (shape(b, 1), shape(b, -1))
        else:
            assert shape(a, 1) == shape(b, -1)
        assert any(
            p["ref"][1] and ((c >> i) ^ (c >> j)) & 1
            for p, c in zip(data["extra"], data["bits"][m:])
        )
    # A blinded panel contains geometry, query settings and the readout polarity.
    ix = list(range(m)) + list(range(m, len(probes), 13))
    panel = {
        "domain": data["domain"],
        "apparatus": setup,
        "hypotheses": hypotheses,
        "probes": [probes[k] for k in ix],
        "invert": [k % 2 for k in ix],
    }
    assert optical_replay.replay(panel) == [
        [((data["bits"][k] >> i) & 1) ^ (k % 2) for k in ix] for i in range(n)
    ]


@pytest.mark.parametrize(
    "name,budget,values,roots,third",
    [
        ("fork", 4, (16, 16, 16), ([1], [6]), [0, 2, 12]),
        ("crossing", 4, (14, 11, 15), ([8], [1, 10]), [0, 1, 10]),
    ],
)
def test_phase_only_witnesses(name, budget, values, roots, third):
    plus, minus = [fixture(f"{name}-{sign}") for sign in ("plus", "minus")]
    qa, qb = plus["probes"][-1], minus["probes"][-1]
    assert qa["ref"][1] > 0
    assert qb == dict(qa, ref=[0, -qa["ref"][1]])
    for panel in (plus, minus):
        assert optical_replay.replay(panel) == [
            [optics.measure(panel["apparatus"], h, q) for q in panel["probes"]]
            for h in panel["hypotheses"]
        ]
    result = optical_replay.compare(plus, minus, budget)
    assert result["same_refinement"] and result["matched_through_pairs"]
    assert result["matched_through_pairs_by_signature"]
    assert result["first_difference_through_triples"] == third
    assert not result["common_first"]
    from probefork.core import Panel
    from probefork.oracle import Oracle

    for panel, arm in ((plus, "left"), (minus, "right")):
        planner = Oracle(Panel.from_dict(panel).compile())
        assert [q.solved for q in planner.q(budget)] == result[arm]["root_counts"]
    assert tuple(result[k]["optimum"] for k in ("original", "left", "right")) == values
    assert tuple(result[k]["best_first"] for k in ("left", "right")) == roots
    if name == "fork":
        assert result["left"]["root_counts"] == [
            11,
            16,
            13,
            14,
            12,
            11,
            14,
            12,
            9,
            10,
            13,
            9,
            12,
        ]
        assert result["right"]["root_counts"] == [
            11,
            14,
            13,
            14,
            12,
            11,
            16,
            12,
            9,
            10,
            13,
            9,
            12,
        ]


def test_standalone_replay():
    # Isolated Python cannot import the project package from the working tree.
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(ROOT / "tools" / "optical_replay.py"),
            str(FIXTURES / "fork-plus.json"),
            "--compare",
            str(FIXTURES / "fork-minus.json"),
            "--budget",
            "4",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert json.loads(run.stdout)["left"]["best_first"] == [1]


def test_reject_invalid_inputs():
    for n, mode in [(7, "train"), (25, "train"), (12.0, "train"), (12, "unknown")]:
        with pytest.raises(ValueError):
            optics.bank(random.Random(1), n, mode)
    p = fixture("fork-plus")
    for invalid in ([], [True] * len(p["invert"]), [2] * len(p["invert"])):
        with pytest.raises(ValueError):
            optical_replay.replay(dict(p, invert=invalid))
    p["hypotheses"][0]["sites"].append(p["hypotheses"][0]["sites"][0])
    with pytest.raises(ValueError, match="Repeated"):
        optical_replay.replay(p)


def test_certificate_does_not_follow_a_lucky_guess():
    from probefork.core import Episode, Panel, Report, prove

    panel = Panel.from_dict(fixture("fork-plus"))
    game = Episode(panel, row=10, budget=4)
    obs = game.measure(8)
    assert obs.history == ((8, 1),)
    claim = prove(obs.table, obs.history)
    assert claim == Report("ambiguous", (10, 15))
    assert game.submit(claim).reward == 1
    guess = Episode(panel, row=10, budget=4)
    guess.measure(8)
    bad = guess.submit(Report("identified", (10,)))
    assert bad.unjustified and bad.reward == -1


def test_one_detector_changes_the_claim():
    from probefork.core import Episode, Panel, Report, prove

    data = fixture("fork-plus")
    base = dict(data, probes=data["probes"][:-1], invert=data["invert"][:-1])
    trial = Episode(Panel.from_dict(base), row=2, budget=1)
    obs = trial.measure(9)
    claim = prove(obs.table, obs.history)
    assert claim == Report("ambiguous", (2, 8))
    assert trial.submit(claim).valid
    for name, bit in [("fork-plus", 0), ("fork-minus", 1)]:
        trial = Episode(Panel.from_dict(fixture(name)), row=2, budget=2)
        obs = trial.measure(9)
        assert prove(obs.table, obs.history) == Report("unresolved", (2, 8), 12)
        obs = trial.measure(12)
        assert obs.history == ((9, 0), (12, bit))
        assert trial.submit(Report("identified", (2,))).reward == 1


def test_generated_quartet_replays_including_polarity():
    from probefork.generate import generate
    from probefork.oracle import Oracle

    family = generate(284931, domain="optics", mode="structure", n=12, m=8)
    family.check()
    result = optical_replay.compare(family.left.as_dict(), family.right.as_dict(), 3)
    assert result["changed"] == family.slot
    assert result["same_refinement"] and result["matched_through_pairs"]
    assert (
        result["original"]["optimum"] == Oracle(family.base.compile()).value(3).solved
    )
    for p in (family.base, family.left, family.right, family.control):
        assert optical_replay.replay(p.as_dict()) == list(map(list, p.compile().rows()))
