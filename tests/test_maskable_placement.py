"""Exercise both public-evidence interfaces through the registered Gym environment."""

import pytest

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("track", ("select", "submit"))
def test_maskable_placement(track, tmp_path):
    gym = pytest.importorskip("gymnasium")
    torch = pytest.importorskip("torch")
    MaskablePPO = pytest.importorskip("sb3_contrib").MaskablePPO
    import probefork.gym  # noqa: F401  register the public interfaces
    from probefork.placement import generate_placement

    torch.set_num_threads(1)
    train = gym.make("ProbeFork-Placement-v0", track=track)
    optic = generate_placement(126000002, domain="optics", attempts=1)
    test = gym.make("ProbeFork-Placement-v0", track=track, pool=(optic,))
    try:
        model = MaskablePPO(
            "MultiInputPolicy", train, seed=372, n_steps=16, batch_size=8, n_epochs=1,
            device="cpu", gamma=1, policy_kwargs={"net_arch": [16]},
        )
        model.learn(total_timesteps=32)
        model.save(tmp_path / track)
        fresh = MaskablePPO.load(tmp_path / track, device="cpu")
        for seed in range(8):
            obs, _ = test.reset(seed=seed)
            for spent in range(4):
                mask = test.unwrapped.action_masks()
                acts = [p.predict(obs, deterministic=True, action_masks=mask)[0]
                        for p in (model, fresh)]
                np.testing.assert_array_equal(*acts)
                assert test.action_space.contains(acts[0])
                operation = int(np.asarray(acts[0]).flat[0])
                assert mask[operation]
                obs, reward, done, cutoff, info = test.step(acts[0])
                assert not cutoff
                if done:
                    assert info["spent"] == spent + (operation < len(obs["readings"]))
                    assert (reward == -1) == (not info["valid"])
                    if track == "select":
                        assert info["valid"]
                    break
                assert reward == 0 and not info
            else:
                pytest.fail("the policy should reach the reporting deadline")
    finally:
        train.close()
        test.close()
