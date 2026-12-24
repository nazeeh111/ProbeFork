"""Focused controls for the supplementary hardware benchmark."""

from __future__ import annotations

from hashlib import sha256
from itertools import combinations

import pytest

from probefork import Family, Oracle, Table

from .certify import frontier, refusal, reference, utility_check
from .devices import DESIGNS, DIGESTS, PEER, device, source
from .icarus import bench, check_bits, reconstruct
from .readout import bounds, check, truth


@pytest.mark.parametrize("name", DESIGNS)
def test_sources_and_tied_high(name):
    assert sha256(source(name).encode("ascii")).hexdigest() == DIGESTS[name]
    chip = device(name)
    assert chip.truth() == chip.truth(chip.one, 1)
    assert all(0 <= pin < out for out, (_, a, b) in enumerate(chip.gates, 17) for pin in (a, b))


def test_declared_approximation_is_healthy():
    accurate = device("add8u_0FP").truth()
    approximate = device("add8u_5HQ").truth()
    assert truth(accurate, 0) == 0 and truth(approximate, 0) == 3
    priority = device("priority_encoder").truth()
    assert truth(priority, 0) == 32
    assert truth(priority, 0x8421) == (1 << 20) + 31


def test_actual_observation_obeys_monitor_boundary():
    _, record, census = check("add8u_0FP")
    assert record["hypotheses"] == 87
    assert record["low_bits"] == [83, 1, 3, 0]
    assert record["peer_low_bits"] == [3, 1]
    assert all((a & 3) == (b & 3) for a, b in record["expected_words"])
    assert census["capable"] == census["paired_diagnostic_inputs"] == 16384
    assert census["paired_stimuli"] == 4128768
    broken = device("mul8u_2AC")
    assert broken.outputs[2] == 5
    peer = device(PEER["mul8u_2AC"]).truth()
    assert (truth(peer, 32) >> 2) & 1 == 0
    assert (truth(peer, 292) >> 2) & 1 == 1
    with pytest.raises(ValueError, match="tied outputs"):
        bounds([31, 31], 2)


def test_icarus_rejects_illegal_data_and_truncation():
    with pytest.raises(ValueError, match="signal"):
        bench("priority_encoder", [("logic;garbage", 0, [0])])
    with pytest.raises(ValueError, match="stimulus"):
        bench("priority_encoder", [("output_valid", 0, [1 << 16])])
    with pytest.raises(ValueError, match="length"):
        reconstruct(b"\x00", [], 9)
    case = {
        "measurements": {"base": [[2, 3, 1]]},
        "columns": {"base": [1]},
        "faults": [{"signal": "good", "stuck": 0}],
    }
    assert check_bits(case, {("good", 0): {3: 0}}) == 1
    with pytest.raises(ValueError, match="column"):
        check_bits(case, {("good", 0): {3: 2}})


def test_prior_frontier_has_a_real_tradeoff():
    # The competing model agrees with one existing word. A validating
    # measurement is necessary, but buying it first can waste a purchase.
    cols = [0xAAAA, 0xCCCC, 0xF0F0, 0xFF00]
    peer = [0, 1, 0, 1]
    assert refusal(cols, peer)[0] is None
    assert frontier(cols, peer, False)(4)["z"] is None
    score = frontier(cols, peer, True)(4)
    assert score == {"x": 15, "z": 14, "critical_prior": "1/17", "strict_opt": 15}
    utility_check(cols, peer, True, 4, score)
    with pytest.raises(ValueError, match="constrained"):
        utility_check(cols, peer, True, 4, dict(score, z=15))
    q = [0x0F0F, 0x3333, 0xAAAA, 0x5555]
    assert refusal(q, [0, 0, 0, 0])[0] == 2
    assert reference(q)(3)["q"][0] == Oracle(Table(16, q)).value(3).solved


def test_complete_library_support_matches_explicit_subsets():
    np = pytest.importorskip("numpy")
    pytest.importorskip("numpy", minversion="2.0.0")
    from .expanded import optimum, support_sizes

    keep = list(range(16))
    all_words = keep + [0, 16, 32, 64, 65, 66, 67, 127]
    counts = support_sizes(all_words, keep)
    for j in (0, 1, 3, 4, 7):
        for subset in combinations(range(7), j):
            mask = sum(1 << k for k in subset)
            brute = [sum((x ^ y) & mask == 0 for y in all_words) for x in keep]
            np.testing.assert_array_equal(counts[:, mask], brute)
    assert optimum(all_words, keep)[4] < 16
    assert optimum(keep, keep)[4] == 16


def test_faulty_trace_cannot_select_from_the_answer():
    np = pytest.importorskip("numpy", minversion="2.0.0")
    from .tables import replay

    t = np.array([[0xAAAA, 0xCCCC, 0xF0F0, 0xFF00, 3, 7, 15]], np.uint32)
    actions = np.zeros((1, 1, 16, 2), np.int8)
    actions[:, :, :, 1] = 1
    _, outside, _ = replay(t, actions, np.ones((1, 7), np.int8))
    assert outside[0, 0] == 0x8888
    actions[0, 0, -1, 0] = 2
    with pytest.raises(ValueError, match="unavailable"):
        replay(t, actions, None)
    actions.fill(0)
    with pytest.raises(ValueError, match="repeated"):
        replay(t, actions, None)


def test_released_panel():
    from .__main__ import export_one
    from .systems import RESULTS

    f = Family.from_dict(export_one(RESULTS, "add8u_0FP-parity-000"))
    f.check()
    assert f.slot == 6
    assert Oracle(f.left.compile()).value(3).solved == 8


def test_factory_positive_and_negative_cases():
    from . import Bench

    with pytest.raises(ValueError, match="expected"):
        Bench("../test")
    maker = Bench("add8u_0FP")
    a = maker.draw(1007, matched=True)
    b = maker.draw(1007, matched=True)
    assert a == b and isinstance(a.fixture, Family)
    assert a.hypotheses[a.healthy].signal == "healthy"
    a.fixture.check()
    f = maker.draw(1007)
    assert f.healthy == a.healthy
    assert f.fixture.compile().m == 7
    with pytest.raises(ValueError, match="seed"):
        maker.draw(1.0)
    with pytest.raises(ValueError, match="attempts"):
        maker.draw(1, attempts=0)


@pytest.mark.parametrize("budget", (1, 2, 3, 4))
def test_loss_bounds_are_simultaneously_sharp(budget):
    from .defer import delayed, replay

    width = 16 >> budget
    cols = [sum(((i // width) >> j & 1) << i for i in range(16)) for j in range(budget)]
    t = Table(16, cols)
    peer = [0] * budget
    original = Oracle(t).value(budget).solved
    opt = frontier(cols, peer, True)(budget)
    z, path = delayed(t, peer)(budget)
    assert original == 16 and opt["x"] == 16 - width
    assert z == opt["z"] == 16 - 2 * width
    assert replay(t, peer, budget, path) == z
    assert path[-1] == budget
    from .defer import fixed_detection

    assert fixed_detection(t, peer, budget)[0] == 0
    with pytest.raises(ValueError, match="premature"):
        replay(t, peer, 2, [budget, 0])
    with pytest.raises(ValueError, match="unresolved"):
        replay(t, peer, 1, [0])


def test_early_or_unneeded_detector():
    from .defer import delayed, replay

    # The extra row can be separated by one of the ordinary tests. After
    # that, giving up the detector leaves one more useful ordinary test.
    t = Table(4, [0, 0b1010, 0b1100])
    peer = (1, 0, 0)
    z, path = delayed(t, peer)(3)
    assert z == 4 and path == (0,)
    assert replay(t, peer, 3, path) == z
    with pytest.raises(ValueError, match="budget"):
        delayed(t, peer)(0)
    # When every nominal word is identical a single final detector suffices.
    assert delayed(Table(4, [0]), [0])(3) == (4, (1,))


def test_adder_worked_counterexample():
    from .example import illustrate
    from .systems import RESULTS

    report = illustrate(RESULTS)
    assert report["minimum_contradiction"] == (0, 5)
    assert report["declared_fault"]["signal"] == "n_33"
    assert report["false_pin_matches"] == 3
    assert report["false_conjunction_matches"] == 0


def test_last_check_matches_simulated_controller():
    np = pytest.importorskip("numpy", minversion="2.0.0")
    from .controller import LastCheck
    from .guard import simulate

    t = Table(16, [0xAAAA, 0xCCCC, 0xF0F0, 0xFF00, 0x1111, 0x8888, 0x3333])
    models = [LastCheck(t, [0, 1, 0, 0, 1, 1, 0], k) for k in (0, 1)]
    paths = np.empty((2, 2, 16, 3), np.int8)
    paths[0] = [0, 1, 2]
    paths[1] = [0, -1, -1]
    live, checked, cost = simulate(models, paths)
    for a in range(2):
        for j, guard in enumerate(models):
            expanded = guard.augmented
            for row_id in range(17):
                history = ()
                for proposal in paths[a, j, 0]:
                    choice = guard.choose(history, 3, int(proposal) if proposal >= 0 else None)
                    if choice is None:
                        break
                    history += ((choice, expanded.read(row_id, choice)),)
                    if choice == 7:
                        break
                assert cost[a, j, row_id] == len(history)
                if row_id < 16:
                    assert live[a, j, row_id] == expanded.survivors(history)
                    assert checked[a, j, row_id] == (history[-1][0] == 7)
                else:
                    assert expanded.survivors(history) == 1 << 16
                    assert history[-1] == (7, guard.nominal_bit ^ 1)
    with pytest.raises(ValueError, match="splitting"):
        guard.choose(((0, 0),), 3, 0)
    with pytest.raises(ValueError, match="binary"):
        LastCheck(t, [0] * 7, 3)
    with pytest.raises(ValueError, match="remaining"):
        guard.choose(((0, 1),), 1, None)


def test_cutpoint_coverage_and_solver_failure():
    from .equations import fixture, validate

    for name in DESIGNS:
        miter = fixture(name)
        assert miter.count(b"assign expect_driver[") == len(device(name).names)
        assert miter.count(b" = pf_cut[") == len(device(name).names)
        assert fixture(name, mutant=True) != miter
    with pytest.raises(ValueError, match="diagnosis"):
        validate(b"SAT proof finished - model found: FAIL!", False)
    with pytest.raises(ValueError, match="diagnosis"):
        validate(b"SAT proof finished - no model found: SUCCESS!", True)
    with pytest.raises(ValueError, match="warning"):
        validate(b"Warning: signal\\nSAT proof finished - no model found: SUCCESS!", False)


def test_archived_trace_from_actual_forced_words():
    pytest.importorskip("numpy", minversion="2.0.0")
    from .trace import inspect

    held = inspect()
    physical = inspect(truth="12")
    assert held["history"] == physical["history"]
    assert not held["support_includes_truth"] and physical["support_includes_truth"]
    safe = inspect(guard=True)
    assert safe["report"]["candidates"] == (16,)
    assert [q["test"] for q in safe["history"]] == [6, 0, 7]
    original = inspect(
        identifier="priority_encoder-parity-009", role="right", truth="3", policy="oracle", budget=4
    )
    assert 3 in original["report"]["candidates"]
    assert original["report"]["verdict"] == "unresolved"
    with pytest.raises(ValueError, match="detector"):
        inspect(identifier="add8u_0FP-parity-027", guard=True)
    with pytest.raises(ValueError, match="competing"):
        inspect(identifier="priority_encoder-pins-000")


def test_unseen_fault_can_only_reach_guard_on_compatible_prefix():
    np = pytest.importorskip("numpy", minversion="2.0.0")
    from .shift import exposure

    paths = np.zeros((2, 16, 3), np.int8)
    paths[0, :, :] = [0, 1, 2]
    paths[1, :, :] = [0, -1, -1]
    cols = [0xAAAA, 0xCCCC, 0xF0F0, 0xFF00]
    peer = [0, 1, 0, 1]
    words = np.arange(16, dtype=np.int32)
    histories = dict(prefix=[0x4444, 0x5555], rival_tests=[3, 2])
    cases, _, _ = exposure(paths, cols, peer, words, histories)
    np.testing.assert_array_equal(cases[0], words % 4 == 2)
    np.testing.assert_array_equal(cases[1], words % 2 == 0)
    with pytest.raises(ValueError, match="disagree"):
        exposure(paths, cols, peer, words, dict(histories, rival_tests=[2, 2]))


def test_smallest_contradiction_and_indistinguishability():
    pytest.importorskip("numpy", minversion="2.0.0")
    from .risk import smallest, state

    assert smallest([1, 2], 0, []) == (0, 1)
    assert smallest([1, 2, 0], 0, []) is None
    assert smallest([1, 2, 1], 1, [0, 2]) == (0,)
    assert state(dict(matches=[], contradiction=(0, 1)), 1) == "out_of_budget"
    assert state(dict(matches=[0], healthy=1), 2) == "matches_fault"
    assert state(dict(matches=[0], healthy=0), 2) == "matches_healthy"


def test_pareto_against_enumerating_both_subtrees():
    """Full-tree enumeration has no distinguished spine or nominal oracle."""
    from functools import cache
    from .coverage import solve

    t = Table(4, [0b1100, 0b1010, 0b0110])
    z = (1, 1, 1)
    omitted = tuple(range(8))
    alarms = (1, 3, 5, 7)
    optimize = solve(t, z, omitted, alarms)
    for label, sets in (("single", alarms), ("nonlinear", ())):
        rows = [(*r, 0) for r in t.rows()] + [(*z, 1)]
        rows.extend(
            tuple((w >> j) & 1 for j in range(3)) + (int(i in sets),) for i, w in enumerate(omitted)
        )

        @cache
        def attainable(live, unused, h, world=tuple(rows)):
            real = [i for i in live if i < 4]
            if 4 in live:
                options = {(len(live) - 1, 0)} if not real else set()
            else:
                coherent = len({world[i] for i in real}) <= 1
                options = {(0, len(real) if coherent else 0)}
            if h:
                for j in unused:
                    a = tuple(i for i in live if world[i][j])
                    b = tuple(i for i in live if not world[i][j])
                    if not a or not b:
                        continue
                    stock = tuple(k for k in unused if k != j)
                    for x, y in attainable(a, stock, h - 1):
                        for u, v in attainable(b, stock, h - 1):
                            options.add((x + u, y + v))
            return options

        for h in (1, 2, 3, 4):
            values = attainable(tuple(range(len(rows))), tuple(range(4)), h)
            frontier = {
                (x, y)
                for x, y in values
                if not any(u <= x and v >= y and (u, v) != (x, y) for u, v in values)
            }
            expected = optimize(h)[0][label]
            assert frontier == {(p["false_rivals"], p["nominal"]) for p in expected}


def test_identical_nominal_detectors_have_a_complete_off_support_collision():
    import gzip
    import json
    from .systems import RESULTS

    with gzip.open(RESULTS / "coverage.jsonl.gz", "rt") as stream:
        rows = list(map(json.loads, stream))
    unique = [r for r in rows if r["budget"] == 3]
    assert len(unique) == 509 and sum(bool(r["permanent"]) for r in unique) == 67
    assert all(r["single"][0]["false_rivals"] == len(r["permanent"]) for r in rows)
    assert sum(len(r["single"]) > 1 for r in rows) == 50
    assert sum(r["single"][-1]["false_rivals"] > 0 for r in rows) == 182
    assert all(len(r["nonlinear"]) == 1 and r["nonlinear"][0]["false_rivals"] == 0 for r in rows)
    assert sum(len(r["permanent"]) for r in unique) == 74
    x = next(r for r in unique if r["id"] == "add8u_0FP-pins-002/ordinary")
    assert x["permanent"] == [6, 12, 51]
    assert x["single"][0]["false_rivals"] == 3
    assert x["nonlinear"][0]["false_rivals"] == 0


def test_compare_accepts_recompression_but_rejects_new_outcome(tmp_path):
    import gzip
    import shutil

    pytest.importorskip("numpy", minversion="2.0.0")
    from .systems import RESULTS
    from .verify import compare

    fresh = tmp_path / "archive"
    shutil.copytree(RESULTS, fresh)
    p = fresh / "reference.jsonl.gz"
    raw = gzip.decompress(p.read_bytes())
    p.write_bytes(gzip.compress(raw, compresslevel=1, mtime=0))
    compare(fresh)
    p.write_bytes(gzip.compress(raw + b"{}\n", compresslevel=1, mtime=0))
    with pytest.raises(ValueError, match="reference.jsonl"):
        compare(fresh)


def test_identical_deployment_and_different_physical_limits():
    from . import DetectorPair

    pair = DetectorPair.archived()
    assert pair.declared.n == 17 and pair.single.n == pair.nonlinear.n == 67
    assert pair.collisions() == (6, 12, 51)
    assert pair.planner().minimum_depth() is None
    assert pair.planner(nonlinear=True).minimum_depth() == 1
    for i, g in enumerate((*pair.selected, 66)):
        assert pair.single.rows()[g] == pair.nonlinear.rows()[g] == pair.declared.rows()[i]
    with pytest.raises(ValueError, match="arm"):
        DetectorPair.archived(role="right")
    with pytest.raises(ValueError, match="detector"):
        DetectorPair.archived("priority_encoder-pins-000")


def test_lab_rewards_only_supported_reports():
    from . import DetectorPair
    from .lab import play

    pair = DetectorPair.archived()

    def interact(steps, nonlinear):
        emitted = []
        commands = iter(steps)

        def ask(_):
            action = next(commands)
            if action == "respond":
                answer = next(s for s in emitted if "returned" in s)
                return "nominal" if answer.endswith("0.") else "rival"
            return action

        score = play(pair, nonlinear=nonlinear, budget=2, seed=101, ask=ask, emit=emitted.append)
        return score, emitted

    assert interact(["nominal"], False)[0] == 0
    assert interact(["rival"], False)[0] == 0
    assert interact(["open"], True)[0] == 0
    assert interact(["7", "rival"], False)[0] == 0
    assert interact(["7", "respond"], True)[0] == 1
    score, lines = interact(["unknown", "7", "7", "tie"], False)
    assert score == 1
    assert any("already used" in line for line in lines)
    assert any("same complete" in line for line in lines)


def test_gymnasium_pool_with_new_fault_draws():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from probefork import Selector
    from probefork.gym import ProbeEnv
    from . import Bench

    bench = Bench("add8u_0FP")
    pool = [bench.draw(seed).fixture for seed in (8801, 8802)]
    env = ProbeEnv(track="select", pool=pool, budget=3)
    try:
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=41)
        cols = tuple(sum(int(bit) << i for i, bit in enumerate(c)) for c in obs["predictions"].T)
        t = Table(16, cols)
        player = Selector(t)
        done = False
        while not done:
            assert set(obs) == {"predictions", "readings", "remaining"}
            history = tuple((i, int(y)) for i, y in enumerate(obs["readings"]) if y >= 0)
            j = player.choose(t.survivors(history), int(obs["remaining"][0]))
            assert j is not None and env.action_masks()[j]
            obs, reward, done, truncated, report = env.step(j)
            assert not truncated
        assert report["valid"] and report["spent"] <= 3
        assert reward == float(report["status"] != "unresolved")
    finally:
        env.close()
