"""The raw controller must be executable from public Gym observations alone."""

import pytest

gym = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")
pytest.importorskip("probefork.gym")
optimal_action = pytest.importorskip("probefork.calibration_gym").optimal_action


@pytest.mark.parametrize("order,budget,trials", [(3, 0, 1), (3, 5, 2), (4, 2, 0), (9, 11, 2)])
def test_calibrate_no_forecasts_or_early_signals(order, budget, trials):
    from gymnasium.utils.env_checker import check_env

    env = gym.make("ProbeFork-Calibrate-v0", order=order, budget=budget, trials=trials)
    check_env(env.unwrapped, skip_render_check=True)
    observation, info = env.reset(seed=117)
    assert info == {} and (observation["histories"] == -1).all()
    while True:
        which = int(observation["stage"])
        assert set(observation) == {"histories", "stage", "remaining"}
        assert (observation["histories"][which + 1 :] == -1).all()
        assert env.observation_space.contains(observation)
        mask = env.unwrapped.action_masks()
        assert mask[-1]
        current = observation["histories"][which, :, 0]
        used = set(current[current >= 0])
        for j in range(order + 4):
            assert mask[j] == (bool(observation["remaining"][0]) and j not in used)
        a = optimal_action(observation, budget=budget)
        assert mask[a]
        observation, reward, done, truncated, info = env.step(a)
        assert not truncated
        if done:
            assert info["valid"] and reward in (0.0, 1.0)
            assert info["calibration_tests"] == trials * budget
            break
        assert reward == 0.0 and info == {}
    with pytest.raises(RuntimeError):
        env.step(0)
    env.close()


def test_public_readouts_are_copies_and_illegal_actions_fail():
    env = gym.make("ProbeFork-Calibrate-v0", grating=True)
    for action in (2, 8, False, -1, 2.0, [2]):
        prior, _ = env.reset(seed=423)
        prior["histories"][0, 0] = [3, 1]
        obs, r, done, _, info = env.step(2)
        assert not done and not r and info == {}
        assert obs["histories"][0, 0, 0] == 2
        _, r, done, _, info = env.step(action)
        assert done and r == -1 and info == {"valid": False, "status": "illegal"}
    env.close()
