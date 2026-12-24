"""Corruption and oracle checks for the independent archived-measurement reader."""

import io
import random
import zipfile
from copy import deepcopy
from pathlib import Path

import pytest

from probefork import Oracle, Table
from tools import check_recordings as audit

DATA = audit.ROOT / "results" / "recordings" / "data"


@pytest.fixture(scope="module")
def sources():
    return audit.read_sources()


def first(cohort):
    return next(audit.records(DATA / f"{cohort}.jsonl.gz"))


def test_corrupted_unused_source_row(monkeypatch):
    read = Path.read_bytes

    def changed(path):
        data = read(path)
        if path.name == "airfoil.dat":
            # Outside the ten selected frequencies.
            return data.replace(b"16000", b"16001", 1)
        return data

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError, match="source airfoil.dat"):
        audit.read_sources()


def test_crossed_group(sources):
    ids = list(range(80))
    random.Random(472131).shuffle(ids)
    ids[0], ids[16] = ids[16], ids[0]
    with pytest.raises(ValueError, match="group or identity"):
        audit.verify_cohort(DATA, "airfoil", "absolute", sources["airfoil"], ids, set(), [])


def test_reject_altered_measurements_and_masks(sources):
    entry = first("airfoil-absolute")
    library = [sources["airfoil"][i] for i in entry["archive_indices"]]
    banks = audit.instruments("airfoil", library, "absolute")
    draw = next(audit.draws("airfoil-absolute-00", banks, False))
    seen = set()
    assert audit.verify_menu(entry, library, draw, seen) == entry["columns"]
    with pytest.raises(ValueError, match="split collision"):
        audit.verify_menu(entry, library, draw, seen)
    for field in ("channel", "twice_cut", "invert", "values", "source", "columns", "invariants"):
        bad = deepcopy(entry)
        panel = bad["panel"]
        if field in ("channel", "twice_cut"):
            panel["probes"][0][field] += 1
        elif field == "invert":
            panel["invert"][0] ^= 1
        elif field == "columns":
            bad["columns"]["random"][0] ^= 1
        elif field == "invariants":
            bad["invariants"]["random"] = "f" * 64
        else:
            panel["hypotheses"][0][field][0] = 1
        with pytest.raises(ValueError):
            audit.verify_menu(bad, library, draw, set())
    q = dict(entry["panel"]["probes"][0])
    q["twice_cut"] += 1  # This changes no bit, but violates the midpoint rule.
    with pytest.raises(ValueError, match="midpoint"):
        audit.response(library, q, 0)


def test_control_arm_is_checked(sources):
    menu = first("iras-paired")
    library = [sources["iras"][i] for i in menu["archive_indices"]]
    banks = audit.instruments("iras", library, "paired")
    draw = next(audit.draws("iras-paired-00", banks, True))
    audit.verify_menu(menu, library, draw, set())
    menu["family"]["arms"]["control"][1] ^= 1
    with pytest.raises(ValueError, match="family or source mismatch"):
        audit.verify_menu(menu, library, draw, set())


@pytest.mark.parametrize("domain", ["airfoil", "iras"])
@pytest.mark.parametrize("kind", audit.KINDS)
def test_budget_and_all_first_actions(domain, kind):
    menu = first(f"{domain}-{kind}")
    slot = menu.get("family", {}).get("slot", -1)
    for cols in menu["columns"].values():
        tree = audit.Tree(cols)
        reference = Oracle(Table(16, tuple(cols)))
        for budget in (3, 4):
            plan = tree.plan(budget, slot)
            values = [reference.value(budget), *reference.q(budget)]
            assert plan["q"] == [v.solved for v in values]
            assert plan["cost"] == [-v.neg_cost for v in values]
            fixed, subset = reference.fixed(budget)
            assert plan["fixed"] == fixed
            assert plan["subset"] == audit.mask(subset)


def test_bad_saved_scores_and_hidden_dependent_actions():
    tree = audit.Tree([0xAAAA, 0xCCCC, 0xF0F0, 0xFF00])
    plan = tree.plan(3, 0)
    assert plan["q"] == [0] * 5
    assert plan["cost"] == [0, 16, 16, 16, 16]
    assert plan["subset"] == 7
    data = {key: v[:] if isinstance(v, list) else [v] for key, v in plan.items()}
    data.update(
        ids=["test"],
        names=["smol:101"],
        traces=[0, 1, 2] * 16,
        live=[257 << (i % 8) for i in range(16)],
    )
    assert list(audit.check_paths(tree, plan, data, 0, 3)) == [("smol:101", (0, 48))]
    for field, index in (
        ("q", 2),
        ("cost", 3),
        ("fixed", 0),
        ("subset", 0),
        ("cell", 0),
        ("never", 0),
        ("traces", 3),
        ("live", 4),
    ):
        corrupt = deepcopy(data)
        corrupt[field][index] ^= 1
        with pytest.raises(ValueError):
            list(audit.check_paths(tree, plan, corrupt, 0, 3))
    data["names"].append("smol:113")
    data["traces"] *= 2
    data["live"] *= 2
    assert len(list(audit.check_paths(tree, plan, data, 0, 3))) == 2
    data["live"][-1] ^= 1
    with pytest.raises(ValueError, match="survivor mask"):
        list(audit.check_paths(tree, plan, data, 0, 3))


def test_full_certification_can_include_ambiguity():
    tree = audit.Tree(first("airfoil-absolute")["columns"]["random"])
    plan = tree.plan(4, -1)
    assert plan["q"][0] == 16
    assert any(c.bit_count() > 1 for c in plan["cell"])


def test_group_report_rejects_corrupt_means_or_membership():
    keys = ("cohort", "group", "policy")
    expected = {("iras-paired", "5", "oracle"): {"rows": 256, "success": 192}}
    header = "cohort,group,designs,policy,success\n"
    line = "iras-paired,5,4,oracle,0.75\n"
    assert audit.check_means(io.StringIO(header + line), keys, expected) == 1
    for bad in ("", line * 2, line.replace("0.75", "0.70"), line.replace(",4,", ",3,")):
        with pytest.raises(ValueError):
            audit.check_means(io.StringIO(header + bad), keys, expected)


def test_reject_malformed_npz_array():
    raw = io.BytesIO()
    header = b"{'descr':'|i1','fortran_order':False,'shape':(3,)}\n"
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr(
            "x.npy",
            b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + b"\x01\xff\x02",
        )
    with zipfile.ZipFile(raw) as z:
        assert list(audit.read_array(z, "x", (3,), "|i1")) == [1, -1, 2]
        with pytest.raises(ValueError, match="shape"):
            audit.read_array(z, "x", (1, 3), "|i1")
        with pytest.raises(ValueError, match="dtype"):
            audit.read_array(z, "x", (3,), "<u4")
