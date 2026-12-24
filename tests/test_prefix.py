"""Exercise integer switch accounting and reject hostile transcript archives."""

import pytest

np = pytest.importorskip("numpy", minversion="2.0")

prefix = pytest.importorskip("experiments.prefix")

pytestmark = pytest.mark.skipif(
    not prefix.LIB.is_file(), reason="build with python -m experiments.prefix --build"
)


@pytest.fixture
def tree():
    # Two coordinates identify all rows. The third test singles out row zero.
    return dict(
        columns=np.array([[3, 5, 1, 0]], np.uint32),
        cell=np.array([[1, 2, 4, 8]], np.uint32),
        q=np.array([[4, 4, 4, 2, 1]], np.int32),
        traces=np.array([[[[0, 1]] * 4], [[[2, -1]] * 4], [[[-1, -1]] * 4]], np.int8),
        live=np.array([[[1, 2, 4, 8]], [[1, 14, 14, 14]], [[15, 15, 15, 15]]], np.uint32),
    )


def test_stop_is_binding_and_lost_count_charged_once(tree):
    result = prefix.measure(tree)
    assert result[:, 0].tolist() == [[4, 4, 4], [4, 2, 1], [4, 0, 0]]
    tree["traces"] = np.asfortranarray(tree["traces"])
    assert np.array_equal(result, prefix.measure(tree))


def test_repeated_word_counts_ambiguity():
    data = dict(
        columns=np.array([[1]], np.uint32),
        cell=np.array([[1, 6, 6]], np.uint32),
        q=np.array([[3, 3]], np.int32),
        traces=np.zeros((1, 1, 3, 1), np.int8),
        live=np.array([[[1, 6, 6]]], np.uint32),
    )
    assert prefix.measure(data).tolist() == [[[3, 3]]]


@pytest.mark.parametrize(
    "key,index,bad",
    [
        ("columns", (0, 0), 31),  # high bit outside population
        ("cell", (0, 2), 5),  # merged incompatible names
        ("q", (0, 0), 3),  # understated reference value
        ("q", (0, 3), 3),  # wrong forced opening
        ("live", (0, 0, 3), 4),  # false report
        ("traces", (0, 0, 0, 0), 4),  # outside menu
        ("traces", (0, 0, 3, 0), 1),  # true-row dependent opening
        ("traces", (0, 0, slice(None), 0), 3),  # constant test
        ("traces", (0, 0, slice(None), 1), 0),  # repeated test
        ("traces", (1, 0, 0, 1), -2),  # wrong sentinel
        ("traces", (2, 0, 3, 1), 2),  # measurement after stop
    ],
)
def test_invalid_evidence_rejected(tree, key, index, bad):
    tree[key][index] = bad
    with pytest.raises(ValueError, match="inconsistent"):
        prefix.measure(tree)


def test_bad_abi_inputs_never_reach_native_code(tree):
    for key, a in tree.items():
        with pytest.raises(ValueError, match="invalid"):
            prefix.measure({**tree, key: a.astype(np.float64)})
    with pytest.raises(ValueError, match="axes"):
        prefix.measure({**tree, "traces": tree["traces"][0]})
    with pytest.raises(ValueError, match="batch size"):
        prefix.measure({**tree, "traces": tree["traces"][:0], "live": tree["live"][:0]})
