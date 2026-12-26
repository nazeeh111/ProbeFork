"""Adversarial Gymnasium submissions must consume the only reporting attempt."""

import pytest

from probefork import UnknownOracle, generate_placement


@pytest.mark.parametrize("placement", [False, True])
def test_ambiguous_action_encoding_cannot_hide_extra_candidates(placement):
    gym = pytest.importorskip("gymnasium")
    import numpy as np

    import probefork.gym
    from probefork.unknown_gym import action, observation

    assert probefork.gym
    if placement:
        pair = generate_placement(124000022, attempts=1)
        env = gym.make("ProbeFork-Placement-v0", pool=[pair], track="submit")
    else:
        env = gym.make("ProbeFork-Unknown-v0", bits=3, target="specimen", track="submit")

    def replay():
        data, _ = env.reset(seed=5)
        planner = UnknownOracle.from_observation(observation(data))
        while True:
            state = observation(data)
            # The SB3 mask may rule out used tests. None of the report
            # dimensions can encode a preferred answer or survivor bit.
            mask = env.unwrapped.action_masks()
            assert mask.shape == (int(env.action_space.nvec.sum()),)
            assert tuple(np.flatnonzero(mask[:state.table.m])) == state.available
            assert mask[state.table.m:].all()
            mask[:] = False
            assert env.unwrapped.action_masks()[state.table.m:].all()
            j = planner.choose(state.remaining, state.live)
            if j is None:
                return action(data)
            data, reward, done, cut, info = env.step(action(data, j))
            assert (reward, done, cut, info) == (0, False, False, {})

    try:
        proof = replay()
        _, reward, done, cut, info = env.step(proof)
        assert (reward, done, cut, info["valid"]) == (1, True, False, True)
        wrong = proof.copy()
        extra = 1 + np.flatnonzero(wrong[1:-1] == 0)[0]
        wrong[extra] = 1
        mask = np.arange(len(proof))
        for invalid in (wrong, np.ma.array(wrong, mask=mask == extra),
                        np.ma.array(proof, mask=mask == 0),
                        np.ma.array(proof, mask=mask == len(proof)-1), [1, [1]]):
            assert np.array_equal(replay(), proof)
            _, reward, done, cut, info = env.step(invalid)
            assert (reward, done, cut, info["valid"]) == (-1, True, False, False)
            with pytest.raises(RuntimeError):
                env.step(proof)
            with pytest.raises(RuntimeError):
                env.unwrapped.action_masks()
    finally:
        env.close()
