"""Regression tests for the numerical study using the released inputs and policies."""

import ast
import tarfile
from collections import defaultdict

import pytest

np = pytest.importorskip("numpy", minversion="2.0")
from experiments import merge, native, provenance, stats  # noqa: E402

RESULTS = provenance.RESULTS
PATHS = RESULTS / "paths"
RUN, SPEC = provenance.design()
SEEDS = RUN["seeds"]


def test_frozen_decision_and_replay_algorithms():
    def decision_code(source):
        return {
            node.name: ast.dump(node)
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name in {"learned", "replay", "eval_panel"}
        }

    with tarfile.open(RESULTS / "audit/frozen-source.tar.gz", "r:gz") as archive:
        frozen = archive.extractfile("experiments/evaluate.py").read()
    assert provenance.sha(frozen) == "fb6885d5fca7084659ac8ae0a1f2d2c035ad7ff0eab2224b60bf458ae3bb4065"
    assert decision_code(frozen) == decision_code((provenance.SPEC / "evaluate.py").read_bytes())


@pytest.fixture(scope="module")
def ledger():
    return provenance.validate_ledger()


def subset(data, seeds):
    """Preserve references and slice all three policy-indexed arrays together."""
    index = [data["names"].tolist().index(name) for name in provenance.roster(RUN, seeds)]
    return {k: (v[index] if k in provenance.OUTPUTS else v) for k, v in data.items()}


def check_left(data, ledger, seeds=SEEDS):
    provenance.authenticate(data, ledger, RUN, "optics", SPEC["optics"], 3, "left", seeds)


def test_verified_archive_and_ordered_seed_blocks(ledger):
    panel, digest = provenance.load_archive(PATHS / "optics-3-left.npz")
    assert provenance.describe(panel, digest, RUN) == ledger["archives"]["optics-3-left.npz"]
    assert len(ledger["archives"]) == 76
    assert ledger["totals"]["episodes"] == 29_203_456
    assert len(ledger["policies"]) == len(panel["names"]) == 158
    first, last = (subset(panel, seeds) for seeds in (SEEDS[:4], SEEDS[4:]))
    check_left(first, ledger, SEEDS[:4])
    check_left(merge.combine([first, last]), ledger)
    with pytest.raises(ValueError, match="overlapping"):
        merge.combine([first, first])
    with pytest.raises(ValueError, match="seed order"):
        check_left(merge.combine([last, first]), ledger)
    with pytest.raises(ValueError, match="seed order"):
        check_left(first, ledger)
    for bad in ([], [101, 101], [113, 101], [107]):
        with pytest.raises(ValueError, match="ordered subset"):
            check_left(first, ledger, bad)


def test_legal_trajectories_under_the_wrong_checkpoint_are_rejected(ledger):
    data = merge.load(PATHS / "optics-3-left.npz")
    indices = [data["names"].tolist().index(tag) for tag in ("smol:101", "smol_init:101")]
    a, b = data["traces"][indices]
    assert (a != b).any(-1).sum() == 5044
    for key in ("traces", "live"):
        data[key][indices] = data[key][indices[::-1]]
    rows = [r for r in merge.stream(RESULTS / "oracles/optics-34.jsonl.gz") if r["budget"] == 3]
    with pytest.raises(ValueError, match="unverified policy trajectories"):
        merge.check(data, rows, 3, "left", ledger=ledger)
    with pytest.raises(ValueError, match="unverified policy trajectories"):
        check_left(subset(data, SEEDS[:4]), ledger, SEEDS[:4])


@pytest.mark.parametrize("key", ["ids", "names", "columns", "slot", "subset", "q", "live"])
def test_mutation_of_one_panel_field_is_rejected(key, ledger):
    data = merge.load(PATHS / "optics-3-left.npz")
    if key in {"ids", "names"}:
        data[key][0] = data[key][1]
    else:
        data[key].flat[0] ^= 1
    with pytest.raises(ValueError):
        check_left(data, ledger)


def test_arm_budget_and_whole_system_order_are_bound(ledger):
    with pytest.raises(ValueError, match="arm or oracle"):
        check_left(merge.load(PATHS / "optics-3-right.npz"), ledger)
    with pytest.raises(ValueError, match="budget"):
        check_left(merge.load(PATHS / "optics-4-left.npz"), ledger)
    data = merge.load(PATHS / "optics-3-left.npz")
    for key in provenance.META:
        data[key] = data[key][::-1]
    for key in ("traces", "live"):
        data[key] = data[key][:, ::-1]
    with pytest.raises(ValueError, match="misordered systems"):
        check_left(data, ledger)


def test_changed_checkpoint_cannot_reuse_the_ledger(monkeypatch):
    target = RESULTS / "weights/smol-101.safetensors"
    cls = type(target)
    original = cls.read_bytes

    def changed(path):
        buf = original(path)
        return buf + b"changed" if path == target else buf

    monkeypatch.setattr(cls, "read_bytes", changed)
    with pytest.raises(ValueError, match="checkpoint"):
        provenance.validate_ledger()


def test_replacement_population_with_a_new_ledger_is_descriptive(ledger, monkeypatch, tmp_path):
    inputs = dict(ledger["inputs"])
    inputs["datasets/optics.jsonl.gz"] = "0" * 64
    monkeypatch.setattr(provenance, "validate_ledger", lambda *_: {**ledger, "inputs": inputs})
    with pytest.raises(ValueError, match="changed population"):
        stats.analyze(PATHS, tmp_path, cohorts=["optics"])


def test_resume_only_promotes_a_matching_staged_archive(tmp_path):
    path = tmp_path / "example.npz"
    staged = path.with_suffix(".partial.npz")
    data = np.arange(5, dtype=np.int32)
    np.savez(staged, values=data)
    before = staged.read_bytes()
    with pytest.raises(ValueError, match="saved arrays differ"):
        merge.write_npz(path, values=data + 1)
    assert staged.read_bytes() == before and not path.exists()
    merge.write_npz(path, values=data)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="incompatible rerun"):
        merge.write_npz(path, values=data.astype(float))
    assert path.read_bytes() == before


def test_stats_require_complete_study_or_explicit_diagnostics(tmp_path, monkeypatch):
    for path in PATHS.glob("optics-*.npz"):
        np.savez_compressed(tmp_path / path.name, **subset(merge.load(path), SEEDS[:4]))
    reports = tmp_path / "tables"
    with pytest.raises(ValueError, match="seed order"):
        stats.analyze(tmp_path, reports, cohorts=["optics"])
    with pytest.raises(ValueError, match="require diagnostics"):
        stats.analyze(tmp_path, reports, cohorts=["optics"], checkpoints=RESULTS / "weights")
    assert not reports.exists()

    # Limit bootstrap work in the portable test. The actual CLI uses the frozen 10,000 draws.
    bootstrap = stats.bootstrap
    monkeypatch.setattr(stats, "bootstrap", lambda delta: bootstrap(delta, draws=32))
    tables = stats.analyze(tmp_path, reports, cohorts=["optics"], diagnostic=True)
    assert tables["contrasts"]
    assert all(r["diagnostic"] == 1 for values in tables.values() for r in values)
    assert all(r["primary"] == 0 and r["level"] == 0.95 for r in tables["contrasts"])
    assert all(r["seeds"] == 4 for r in tables["contrasts"])
    with pytest.raises(ValueError, match="distinct"):
        stats.analyze(tmp_path, reports, cohorts=["optics", "optics"], diagnostic=True)


def test_shared_contrast_helper_cannot_promote_a_policy_name():
    tables = defaultdict(list)
    stats.contrasts(tables, "optics", "avg", ["smol:101", "smol_init:101"],
                    {"success": np.array([[1.0], [0.0]])}, [("smol", "smol_init")])
    row, = tables["contrasts"]
    assert row["primary"] == 0 and row["level"] == 0.95


@pytest.fixture
def evaluator():
    if not native.OBJECT.is_file():
        pytest.skip("build the native library for checkpoint tests")
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments import evaluate

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            yield evaluate
    finally:
        torch.set_num_threads(threads)


def test_stale_evaluation_rejected_with_identical_roster(tmp_path, evaluator):
    catalog = RESULTS / "datasets/raw-circuit.jsonl.gz"
    args = [catalog, tmp_path]
    weights = RESULTS / "weights"
    models = evaluator.load_agents(weights, ["standard"], [139])
    evaluator.evaluate(*args, models, [139], 3)
    path = tmp_path / "raw-circuit-3-random.npz"
    before = path.read_bytes()
    data = merge.load(path)
    assert data["names"][-2:].tolist() == ["init:139", "standard:139"]
    assert (data["traces"][-2] != data["traces"][-1]).any(-1).sum() > 0
    evaluator.evaluate(*args, models, [139], 3)
    assert path.read_bytes() == before
    stale = [models[0], ("standard:139", models[0][1], "standard")]
    with pytest.raises(ValueError, match="traces mismatch.*standard:139"):
        evaluator.evaluate(*args, stale, [139], 3)
    with pytest.raises(ValueError, match="names mismatch"):
        evaluator.evaluate(*args, stale[-1:], [139], 3)
    assert path.read_bytes() == before


def test_equal_features_can_choose_distinct_experiments(evaluator):
    """The last query is tied in features. Rounding of one-state logits is platform specific."""
    data = merge.load(PATHS / "optics-3-left.npz")
    i = data["ids"].tolist().index("optics-00007")
    j = data["names"].tolist().index("smol:101")
    path = data["traces"][j, i:i + 1].copy()
    columns = data["columns"][i:i + 1]
    assert path[0, 0].tolist() == [1, 5, 2]
    live = int(evaluator.replay(16, columns, path[:, :, :2])[0][0, 0])
    assert live == 45083
    x, mask = native.inputs(16, columns, 1, [live])
    assert mask[0, 2] and mask[0, 6]
    np.testing.assert_array_equal(x[0, 2], x[0, 6])
    actor, _ = evaluator.restore(RESULTS / "weights/smol-101.safetensors")
    torch = evaluator.torch
    logits = actor(torch.from_numpy(x), torch.from_numpy(mask))[0].numpy()
    np.testing.assert_allclose(logits[[2, 6]], logits.max(), rtol=1e-5)
    assert data["live"][j, i, 0] != data["cell"][i, 0]
    # Apply the alternate tie to the entire public state, never just to one truth.
    same_state = (live >> np.arange(16)) & 1
    path[0, same_state.astype(bool), 2] = 6
    changed, cell, _ = evaluator.replay(16, columns, path)
    assert changed[0, 0] == cell[0, 0] == 1
