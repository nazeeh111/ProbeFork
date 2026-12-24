"""Hand-off schedule arithmetic, stopping rules and a real optical panel."""

from pathlib import Path

import pytest

from experiments.handoff.rules import SEEDS, policies, stages_for
from probefork import Handoff, Table

np = pytest.importorskip("numpy", minversion="2")
native = pytest.importorskip("experiments.native")
analyze = pytest.importorskip("experiments.handoff.analyze")
load = pytest.importorskip("experiments.merge").load


def test_deterministic_means_and_no_fake_seed_replication():
    x = np.array([[0.5, -0.5, 0.25, 0.25]])
    row, values = analyze.compare(x, False, deterministic=True)
    assert row["replicates"] == 1 and row["positive"] == 1
    assert values.tolist() == [0.125]
    assert row["level"] == row["low"] == row["high"] == ""
    with pytest.raises(ValueError):
        analyze.compare(x, False)
    with pytest.raises(ValueError):
        analyze.compare(x, True, deterministic=True)
    with pytest.raises(ValueError):
        analyze.compare(np.zeros((len(SEEDS), 256)), True)
    with pytest.raises(ValueError):
        analyze.compare(np.full((len(SEEDS), 512), np.nan), True)


def test_release_hybrid_trajectories_on_real_apertures():
    folder = Path(__file__).resolve().parents[1] / "results" / "handoff" / "paths"
    for b in (3, 4):
        data = load(folder / f"aperture-{b}-left.npz")
        names = data["names"].tolist()
        assert names == list(policies())
        assert data["stages"].tolist() == stages_for(names, b)
        for index in (0, 53, 250, 511):
            table = Table(16, tuple(map(int, data["columns"][index])))
            for suffix, label in [(1, "EEX"), (2, "EED")]:
                policy = Handoff(table, b, suffix=suffix)
                pos = names.index(label)
                for truth in range(table.n):
                    live = table.full
                    for remaining, j in zip(
                        range(b, 0, -1), data["traces"][pos, index, truth], strict=True
                    ):
                        choice = policy.choose(live, remaining)
                        assert j == (-1 if choice is None else choice)
                        if choice is not None:
                            col = table.columns[choice]
                            live &= col if table.read(truth, choice) else ~col
                    assert live == data["live"][pos, index, truth]


@pytest.mark.skipif(not native.OBJECT.is_file(), reason="requires the numerical kernels")
def test_orders_detect_an_incompatible_prefix_and_replay():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.handoff.evaluate import check_prefixes, verify_suffix

    folder = Path(__file__).resolve().parents[1] / "results" / "handoff" / "paths"
    data = load(folder / "aperture-4-left.npz")
    names = data["names"].tolist()
    paths = data["traces"][:, :2].copy()
    check_prefixes(names, data["stages"], paths)
    verify_suffix(data["columns"][:2], 4, names, paths)
    paths[names.index("ELX:101"), 0, :, 0] = -1
    with pytest.raises(ValueError, match="prefix"):
        check_prefixes(names, data["stages"], paths)
    with pytest.raises(ValueError):
        verify_suffix(data["columns"][:2], 4, names, paths)
