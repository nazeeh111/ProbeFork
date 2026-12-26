"""Execute the two fixed-success counterexamples as optical and digital experiments."""

from itertools import permutations
import shutil

import pytest

from probefork import Oracle, Table, batch_cells, batch_openings
from probefork.realize import construction, realize
from tools.bindingcheck import EXPECTED, lift
from tools.optical_replay import replay
from tools.verilog_replay import _combined, _simulate, _split

CASES = (("fixed-value", "value7"), ("fixed-opening", "pinned8"))


def projections(t):
    """Discard only the association between two answers within each pair."""
    for j, second in permutations(range(t.m), 2):
        cells = batch_cells(t, j, second)
        u, v, w, x = cells.hits
        yield cells.mass, (u+v, w+x, u+w, v+x)


@pytest.mark.parametrize("example,seed", CASES)
def test_all_reading_margins_match_but_their_joint_information_matters(example, seed):
    joint = construction(example)
    a, b = [Table(joint.n, (*joint.columns[:-3], x)) for x in joint.columns[-3:-1]]
    assert list(projections(a)) == list(projections(b))
    assert any(batch_cells(a, i, j) != batch_cells(b, i, j)
               for i, j in permutations(range(a.m), 2))
    assert (batch_openings(a), batch_openings(b)) == EXPECTED[seed]


@pytest.mark.parametrize("example,seed", CASES)
def test_rising_order_against_independent_word_construction(example, seed):
    for order in range(2, 8):
        joint = construction(example, order)
        target = lift(seed, order-2, codes=example == "fixed-opening")
        assert (joint.n, joint.m) == (target.n, target.width + 2)
        words = [sum(x << j for j, x in enumerate(row)) for row in joint.rows()]
        for index, arm in enumerate((target.left, target.right)):
            assert tuple((v % target.e) | ((v >> index) & target.e) for v in words) == arm
            if order > 4:
                continue
            table = Table(joint.n, (*joint.columns[:-3], joint.columns[-3+index]))
            q = [v.solved for v in Oracle(table).q(order+1)]
            scale = 1 << (order-2)
            if example == "fixed-value":
                assert max(q) == (4-index) * scale
            else:
                assert q[index] == max(q) == (4 if order == 2 else 11 * scale // 2 - 2)
                assert q[1-index] == max(q[:index]+q[index+1:]) == 5 * scale - 2


@pytest.mark.parametrize("example,seed", CASES)
@pytest.mark.parametrize("device,order", (("grating", 3), ("aperture", 2)))
def test_fixed_successes_by_complex_field_sum(example, seed, device, order):
    joint = construction(example, order)
    family = realize(joint, device)
    for i, panel in enumerate((family.left, family.right, family.control)):
        expected = Table(joint.n, (*joint.columns[:-3], joint.columns[i-3]))
        assert tuple(map(tuple, replay(panel.as_dict()))) == tuple(expected.rows())


@pytest.mark.skipif(not all(shutil.which(p) for p in ("iverilog", "vvp")), reason="needs Icarus")
def test_fixed_successes_by_verilog_fault_injection():
    cases = [(construction(example, order), order) for example, _ in CASES for order in (2, 3)]
    inputs = [realize(joint, "circuit").as_dict() for joint, _ in cases]
    circuits = _simulate([_combined(x) for x in inputs])
    for (joint, _), data, matrix in zip(cases, inputs, circuits, strict=True):
        computed = _split(data, matrix)
        old = joint.columns[:-3]
        for name, add in zip(("base", "left", "right", "control"),
                             ((), *((c,) for c in joint.columns[-3:])), strict=True):
            expected = Table(joint.n, old+add)
            assert tuple(map(tuple, computed[name])) == tuple(expected.rows())
