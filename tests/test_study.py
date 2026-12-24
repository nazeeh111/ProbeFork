"""Study launch and replay checks including corruptions of real records."""

import gzip
import json
from pathlib import Path
import shutil
import sys

import pytest

from tools import study

BASE = study.RELEASE


@pytest.mark.parametrize("stage", study.STAGES)
def test_show(monkeypatch, capsys, tmp_path, stage):
    out = tmp_path / "untouched"
    monkeypatch.setattr(sys, "argv", ["study", stage, str(out), "--show"])
    study.main()
    plan = capsys.readouterr().out
    assert not out.exists()
    assert "-m experiments.native" in plan
    if stage == "generate":
        assert plan.count(" -m experiments.catalog ") == 3
        assert "tools.check_solvers" in plan
        assert "tools.check_data" in plan
    if stage in {"main", "all"}:
        assert "experiments.train " in plan and "--batch 48" in plan
        assert "--gradients" in plan
        assert "experiments.provenance " in plan
        assert "--replay" in plan and "--write" in plan
    if stage in {"readers", "all"}:
        assert plan.count(" -m experiments.reader ") == 2
        assert plan.count(" -m experiments.calibration ") == 2
    if stage in {"text", "all"}:
        assert "experiments.text_train " in plan
        assert "experiments.text_eval " in plan


def test_no_rewrite(tmp_path):
    for out in (BASE, BASE / "weights", BASE.parent):
        with pytest.raises(ValueError):
            study.validate_destination(out)
    data = Path("datasets") / "matched.jsonl.gz"
    repo = study.Study(tmp_path)
    repo.copy(data)
    repo.copy(data)
    a, b = tmp_path / data, BASE / data
    assert not a.samefile(b)
    assert study.compare_archive(a, b, catalog=True)["rows"] == 1536
    with a.open("ab") as fp:
        fp.write(b"!")
    with pytest.raises(ValueError, match="differs"):
        repo.copy(data)


def test_replay_record_types_and_counts(tmp_path):
    x, y = (tmp_path / f"{i}.gz" for i in range(2))

    def save(f, rows):
        with gzip.open(f, "wt") as fp:
            fp.writelines(json.dumps(dict(config="pin", k=r)) + "\n" for r in rows)

    save(x, [1, 2])
    for change in ([True, 2], [1, 2, 3], [1], [1, 2.0]):
        save(y, change)
        with pytest.raises(ValueError):
            study.compare_archive(x, y, catalog=True)


def test_actual_replay_roster():
    pytest.importorskip("numpy")
    from tools.compare_replay import archive_names

    names = sorted(archive_names())
    assert len(names) == 76
    for folder in ("paths", "reports", "witness-reports"):
        assert names == sorted(p.name for p in (BASE / folder).glob("*.npz"))
    assert sorted(archive_names(text=True)) == sorted(
        p.name for p in (BASE / "text/paths").glob("*.npz")
    )


def test_replay_npz(tmp_path):
    np = pytest.importorskip("numpy")
    from tools.compare_replay import compare_npz

    a, b = (tmp_path / f"{i}.npz" for i in range(2))
    x = np.arange(9, dtype=np.int8)
    np.savez_compressed(a, live=x, ids=np.array(["case"]))
    np.savez(b, ids=np.array(["case"]), live=x)
    out = compare_npz(a, b)
    assert out["entries"] == 9 and out["reference"] != out["replay"]
    for bad in (x[::-1], x.reshape(3, 3), x.astype(np.int16)):
        np.savez(b, live=bad, ids=np.array(["case"]))
        with pytest.raises(ValueError, match="live"):
            compare_npz(a, b)
    with pytest.raises(ValueError, match="separate"):
        compare_npz(a, a)


def test_only_timings_may_change(tmp_path):
    pytest.importorskip("numpy")
    from tools.compare_replay import compare_csv

    x, y = BASE / "tables/training.csv", tmp_path / "copy.csv"
    rows = x.read_text().splitlines()
    first = rows[1].split(",")
    for key, valid in zip(
        ("cpu_s", "wall_s", "rewarded", "params"), (True, True, False, False), strict=True
    ):
        row = first[:]
        row[rows[0].split(",").index(key)] = "999"
        y.write_text("\n".join([rows[0], ",".join(row), *rows[2:]]) + "\n")
        with pytest.raises(ValueError):
            compare_csv(x, y)
        if valid:
            assert compare_csv(x, y, timed=True)["rows"] == 120
        else:
            with pytest.raises(ValueError):
                compare_csv(x, y, timed=True)


def test_reader_check(tmp_path):
    pytest.importorskip("safetensors")
    pytest.importorskip("torch")
    from tools.compare_replay import reader_fit

    x = BASE / "witness/reader-101.safetensors"
    y = tmp_path / x.name
    shutil.copyfile(x, y)
    log = y.with_suffix(".json")
    shutil.copyfile(x.with_suffix(".json"), log)
    assert reader_fit(x, y, 101)["steps"] == 480
    shutil.copyfile(x.with_name("reader-113.safetensors"), y)
    with pytest.raises(ValueError, match="weights"):
        reader_fit(x, y, 101)
    log.write_text(json.dumps(dict(seed=101)))
    with pytest.raises(ValueError, match="history"):
        reader_fit(x, y, 101)
