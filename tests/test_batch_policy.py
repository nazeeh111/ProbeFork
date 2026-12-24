"""A batched deployment cannot use padding as a test or depend on a hidden row index."""

import pytest

from probefork.realize import construction, realize

np = pytest.importorskip("numpy")
pytest.importorskip("sb3_contrib")
ppo = pytest.importorskip("examples.pooled_ppo")


class Actor:
    def __init__(self, reply):
        self.reply = reply

    def predict(self, obs, deterministic, action_masks):
        assert deterministic
        n = len(obs["readings"])
        # These are caller-owned copies, never the authority for scoring.
        action_masks[:] = True
        obs["readings"][:] = 1
        return self.reply(n), None


@pytest.fixture(scope="module")
def panel():
    return realize(construction("pooled")).left.compile()


@pytest.mark.parametrize(
    "proposal",
    [
        lambda n: np.full(n, -1),
        lambda n: np.full(n, 13),
        lambda n: np.full(n, 6),  # second device before finishing the first
        lambda n: np.zeros(n, dtype=float),
        lambda n: np.zeros(n, dtype=bool),
        lambda n: np.zeros((n, 1), dtype=int),
        lambda n: np.array(1),
    ],
)
def test_padding_range_serial_and_shape_rejected(panel, proposal):
    with pytest.raises(ValueError, match="invalid reading"):
        ppo.exhaustive(panel, True, Actor(proposal))


def test_consistent_decision_only(panel):
    with pytest.raises(ValueError, match="identical public inputs"):
        ppo.exhaustive(panel, False, Actor(lambda n: np.arange(n) % 2))
    result = ppo.exhaustive(panel, True, Actor(lambda n: np.full(n, 12)))
    assert (result["readings"] == -1).all()
    assert not result["spent"].any()
    assert not result["success"].any()
