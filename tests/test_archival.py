"""Check the archived-measurement transfer on actual comparator families."""

from copy import deepcopy
import gzip
import json
from pathlib import Path

import pytest

from probefork import UnknownEpisode, UnknownOracle, Utility
from tools.unknowncheck.planner import cells, fixed
from tools.readergap.prices import calculate


@pytest.fixture(scope="module")
def study():
    pytest.importorskip("numpy")
    from experiments.archival import evaluate
    return evaluate


@pytest.mark.parametrize("source", ["airfoil", "iras"])
def test_recorded_worlds_and_optimizers(study, source):
    with gzip.open(study.DATA/f"{source}-paired.jsonl.gz", "rt") as stream:
        row = json.loads(next(stream))
    tables = study.rebuild(row)
    words = tuple(tuple(sum(x << j for j, x in enumerate(bits)) for bits in t.rows())
                  for t in tables)
    priority = (1, 2, 3, 0, 6, 5, 4)
    p = row["family"]["slot"]
    ordinary = [j for j in range(7) if j != p]
    masks = tuple(tables[0].columns[j] for j in ordinary)
    masks += (*(t.columns[p] for t in tables), 0)
    for h in (3, 4):
        actual = study.evaluate(tables, priority, h, {"ship": Utility.shipped()})
        limits = actual["limits"]
        other = cells(words, 7, h)._asdict()
        for field in ("public", "public_cost", "assisted", "assisted_cost",
                      "low", "high", "cheap_low", "cheap_high"):
            assert limits[field] == other[field.replace("public", "specimen")]
        separate = calculate(16, masks, h)
        for kind, expected in zip(("public", "assisted"), separate["openings"], strict=True):
            assert [limits[kind+"_openings"][j][0] for j in ordinary+[p]] == expected
        traces = actual["traces"]
        assert traces[actual["lookup"]["fixed"]]["public"].bit_count() == fixed(words, 7, h)
        agent = traces[actual["lookup"]["ship"]]
        for world in range(32):
            trial = UnknownEpisode(tables, world//16, world % 16, h, target="specimen")
            node = 0
            while node < len(agent["tree"]) and (action := agent["tree"][node]) >= 0:
                response = trial.measure(action).history[-1][1]
                node = 2*node+1+response
            terminal = trial.observe()
            result = trial.submit(terminal.prove())
            assert terminal.live == agent["live"][world]
            assert result.spent == agent["spent"][world]
            assert result.valid and result.reward == (agent["public"] >> world) & 1
    lengths = study.minimum_proofs(UnknownOracle(tables, target="specimen"))
    for i, w in enumerate(words[0]+words[1]):
        harmful = [w ^ v for j, v in enumerate(words[0]+words[1]) if i % 16 != j % 16]
        candidates = (m.bit_count() for m in range(128) if all(c & m for c in harmful))
        assert lengths[i] == min(candidates, default=8)
    for name in ("values", "source"):
        bad = deepcopy(row)
        bad["family"]["base"]["hypotheses"][0][name][0] = -1
        with pytest.raises(ValueError):
            study.rebuild(bad)
    bad = deepcopy(row)
    bad["columns"]["left"][0] ^= 1
    with pytest.raises(ValueError):
        study.rebuild(bad)


def test_crossed_inference_and_preservation(study, tmp_path):
    import numpy as np
    from experiments.archival import analyze

    rng = np.random.default_rng(1791)
    x, y = analyze.draws(rng, 2), analyze.draws(rng, 3)
    delta = np.array([[.5, -.25, .25], [0., -.5, .25]])
    result = analyze.describe(delta, x, y)
    rng = np.random.default_rng(1791)
    runs = rng.integers(0, 2, (20000, 2, 1))
    groups = rng.integers(0, 3, (20000, 1, 3))
    samples = delta[runs, groups].mean(axis=(1, 2))
    assert result["difference"] == delta.mean()
    assert (result["low"], result["high"]) == pytest.approx(np.quantile(samples, [.025, .975]))
    assert result["omit_low"] == -.0625 and result["omit_high"] == .25
    path = Path(tmp_path)/"records"
    study.seal(path, b"measured", False)
    with pytest.raises(ValueError):
        study.seal(path, b"altered", False)
    study.seal(path, b"measured", True)


def test_stopping_prices_from_individual_proofs(study):
    """Use every affordable continuation batch, independent of Bellman values."""
    from collections import Counter
    from itertools import combinations
    from experiments.archival.stopping import after

    with gzip.open(study.DATA/"airfoil-paired.jsonl.gz", "rt") as stream:
        tabs = study.rebuild(json.loads(next(stream)))
    q = UnknownOracle(tabs, target="specimen")
    table = q.table
    feasible = sum(s for s in table.blocks if q.now(s))
    priority = (6, 0, 1, 2, 3, 5, 4)
    run = study.evaluate(tabs, priority, 4, {"ship": Utility.shipped()})
    for trace in run["traces"]:
        expected = Counter(trials=32, purchases=sum(trace["spent"]))
        for world in range(32):
            path, node = (), 0
            for depth in range(trace["spent"][world]):
                survivors = table.survivors(path)
                if q.now(survivors):
                    reason = "proved"
                elif not survivors & feasible:
                    reason = "impossible"
                else:
                    reason = "deadline"
                    for tests in combinations(range(7), 4-depth):
                        cells = [survivors]
                        for j in tests:
                            c = table.columns[j]
                            cells = [v for s in cells for v in (s & c, s & ~c) if v]
                        if any(q.now(s) for s in cells):
                            reason = None
                            break
                if reason:
                    expected[reason] += trace["spent"][world]-depth
                    break
                test = trace["tree"][node]
                bit = table.read(world, test)
                path += ((test, bit),)
                node = 2*node+bit+1
        assert after(q, feasible, 4, trace) == expected
    ship = run["traces"][run["lookup"]["ship"]]
    assert ship["live"][0] == 1 and ship["spent"][0] == 4
    assert after(q, feasible, 4, ship)["proved"] >= 2


@pytest.mark.parametrize("source,boundary,count", [("airfoil", 6, 5), ("iras", 44, 33)])
def test_archived_comparators(study, source, boundary, count):
    """Each instrument really is a within-band midpoint of recorded differences."""
    from collections import Counter
    from itertools import pairwise

    path = study.DATA/f"{source}-paired.jsonl.gz"
    assert study.digest(path) == study.PAIRS[source]
    groups = Counter()
    with gzip.open(path, "rt") as stream:
        for raw in stream:
            row = json.loads(raw)
            groups[row["group"]] += 1
            base = row["family"]["base"]
            assert base["apparatus"]["ordinary"] == boundary
            sensors = base["probes"]+[r[0] for r in row["family"]["arms"].values()]
            assert len(sensors) == 9
            for k, sensor in enumerate(sensors):
                high, low = sensor["channel"], sensor["minus"]
                assert 0 <= low < high < len(base["apparatus"]["channels"])
                assert (low >= boundary) == (high >= boundary) == (k >= 6)
                if source == "iras":
                    assert high == low+1
                differences = sorted({h["values"][high]-h["values"][low]
                                      for h in base["hypotheses"]})
                assert sensor["twice_cut"] in {x+y for x, y in pairwise(differences)}
    assert groups == {group: 4 for group in range(count)}


def test_frozen_airfoil_score_separates_from_its_own_sign(study):
    """A correct identity predicate can pick a worse experiment before thresholding."""
    with gzip.open(study.DATA/"airfoil-paired.jsonl.gz", "rt") as stream:
        row = next(x for x in map(json.loads, stream) if x["id"] == "airfoil-paired-01-2")
    tables = study.rebuild(row)
    episode = UnknownEpisode(tables, 1, 8, 4, target="specimen")
    root = episode.observe()
    utility = Utility.shipped()
    priority = (1, 2, 4, 3, 5, 0, 6)
    agent = utility.planner(root, priority=priority)
    binary = utility.sign.planner(root)
    optimum = binary.value(4)
    assert (optimum.solved, optimum.neg_cost) == (20, -118)
    assert agent.choose(4) == 3 and binary.q(4)[3].solved == 20
    state = episode.measure(3)
    assert state.history == ((3, 1),)
    assert agent.choose(3, state.live) == 5
    scores = dict(agent._branches(state.live, 3))
    assert scores[5] == pytest.approx(-18.186722, abs=5e-7)
    assert scores[1] == pytest.approx(-18.572909, abs=5e-7)
    prices = binary.q(3, state.live)
    assert (prices[5].solved, prices[1].solved) == (9, 10)
    tree = study.deploy(root.table, agent.choose, 4)
    scored = study.evidence(root.table, tree, 4)
    assert (scored["public"].bit_count(), sum(scored["spent"])) == (19, 127)


def test_threshold_scope_of_all_48_frozen_heads():
    path = Path(__file__).resolve().parents[1]/"results/archival/weights.json"
    weights = json.loads(path.read_bytes())
    for label in ("plan", "sample"):
        for seed in range(26001, 26025):
            rule = Utility(*weights[f"{label}-{seed}"]).sign
            assert rule.limit() == 2
            assert rule.counterexample(2) is None
            assert rule.counterexample(3) is not None
    assert Utility(*weights["hand"]).sign.limit() is None
