"""Check the exploratory multiplicity diagnosis against the archived policies."""

from fractions import Fraction

import pytest

np = pytest.importorskip("numpy", minversion="2")


def test_sign_coordinates_and_boundary():
    from experiments.extension.diagnose import decompose

    assert decompose([3, 1, -2]) == (1, Fraction(3, 2), [])
    assert decompose([4, 1, -2]) == (1, 2, [])
    assert (1, 0) in decompose([2, 1, -2])[2]
    assert (0, 2) in decompose([3, 0, -1])[2]
    with pytest.raises(ValueError, match="decreasing"):
        decompose([3, 1, -1])


def test_archive_and_changed_root():
    from experiments.extension.diagnose import STUDY, diagnose

    with np.load(STUDY/"deployment.npz", allow_pickle=False) as saved:
        data = {k: saved[k] for k in ("columns", "roster", "actions", "record", "weights")}
    report = diagnose(data)
    assert report["plan-fixed"]["first"] == 9796
    assert report["plan-extended"]["first"] == 48
    assert report["sample-fixed"]["ever"] == 461952
    assert report["sample-extended"]["ever"] == 57412
    for m, count in (("plan", 1), ("sample", 14)):
        before, after = report[m+"-fixed"], report[m+"-extended"]
        assert before["fixed_domain_pass"] == after["full_domain_pass"] == 24
        assert before["full_domain_pass"] == 0 and all(row[0] == 0 for row in before["wrong_cells"])
        assert after["distinct_tree_vectors"] == count
    data["record"][0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="disagrees"):
        diagnose(data)
