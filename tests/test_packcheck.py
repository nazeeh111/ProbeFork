"""Cross-check the independent dynamic program by listing small path choices."""

from fractions import Fraction as F
from itertools import product
import json
from math import prod
from pathlib import Path

import pytest

from tools.packcheck import envelope, prices, read, verify


SMALL = Path(__file__).resolve().parents[1]/"tools/resetlp/certificates.json"


def exhaustive(y):
    """List all subset sizes and compute the union probabilities from scratch."""
    depth = len(y)
    best = [F(0)]*(depth+1)
    choices = []
    for d in range(1, depth+1):
        paths = list(product((0, 1), repeat=d-1))
        options = []
        for r in range(len(paths)+1):
            cost = len({p[:i] for p in paths[:r] for i in range(d)})
            if cost > depth:
                break
            options.append((cost, F(len(paths)-r, len(paths))))
        choices.append(options)
    for batch in product(*choices):
        cost = sum(c for c, _ in batch)
        if cost <= depth:
            total = sum(v*(1-prod(q for _, q in batch[i:])) for i, v in enumerate(y))
            best[cost] = max(total, best[cost])
    return tuple(best)


def test_released_certificates():
    result = read(SMALL)
    assert sorted(result) == list(range(3, 13))
    assert result[4] == F(7, 3) and result[12] == F(184208167, 312480)


def test_every_cost_against_full_packing_enumeration():
    for length in range(1, 9):
        for shift in (0, 2, 3):
            y = tuple(F((d+shift) % 4, 3*d+5) for d in range(length))
            assert envelope(y, prices(length)) == exhaustive(y)


def test_scale_and_reachability_at_depth_128():
    y = (F(1, 97),)+(F(0),)*127
    # With a single path at depth one, all the mass is captured. A second
    # distinct depth can fill the remaining cost exactly unless that cost is one.
    values = envelope(y, prices(128))
    assert values == (0, F(1, 97), F(1, 194))+(F(1, 97),)*126


def test_rejects_false_optima_even_with_matching_objectives():
    record = json.loads(SMALL.read_bytes())[1]
    with pytest.raises(ValueError, match="infeasible primal"):
        verify(dict(record, increments=["0", "14/3"]))
    with pytest.raises(ValueError, match="underfunded"):
        verify(dict(record, dual=[["7/3", [[1, 1]]]]))
    with pytest.raises(ValueError, match="dual objective"):
        verify(dict(record, dual=[["20", [[2, 1]]]]))
    with pytest.raises(ValueError, match="primal objective"):
        verify(dict(record, ratio="2"))


@pytest.mark.parametrize("change", [
    {"budget": True}, {"increments": ["4/3"]}, {"increments": [1, 1]},
    {"ratio": "7/0"}, {"ratio": "2.33333"}, {"ratio": " 7/3"}, {"unknown": 1},
    {"dual": [["-1", [[1, 1]]]]}, {"dual": [["1", []]]},
    {"dual": [["1", [[1, 1], [2, 1]]]]}, {"dual": [["1", [[1, 1], [1, 1]]]]},
    {"dual": [["1", [[1, 2]]]]}, {"dual": [["1", [[2, True]]]]},
    {"dual": [["1", [[False, 1]]]]}, {"dual": [["1", [[1, 0]]]]},
    {"dual": [["1", [[2]]]]}, {"dual": [["1", [[1, 1]]], ["2", [[1, 1]]]]},
])
def test_rejects_malformed_rows(change):
    record = json.loads(SMALL.read_bytes())[1]
    with pytest.raises(ValueError):
        verify({**record, **change})


def test_bad_list(tmp_path):
    record = json.loads(SMALL.read_bytes())[0]
    path = tmp_path/"invalid.json"
    for data in ("[]", "{}", '[{"budget":3,"budget":4}]', json.dumps([record, record])):
        path.write_text(data)
        with pytest.raises(ValueError):
            read(path)
