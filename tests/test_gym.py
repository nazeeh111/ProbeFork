"""Real Gymnasium episodes and all three submission contracts."""
import pytest

gym=pytest.importorskip("gymnasium")
import numpy as np
from gymnasium.utils.env_checker import check_env

from probefork import Oracle, Table, indices, prove
from probefork.gym import ProbeEnv


def table_from_obs(obs):
    rows=obs["predictions"]
    return Table(len(rows),tuple(sum(int(b)<<i for i,b in enumerate(c)) for c in rows.T))


@pytest.mark.parametrize("track,tag",[("select","ProbeFork-Select-v0"),("verdict","ProbeFork-v0"),
                                      ("submit","ProbeFork-Submit-v0")])
def test_registry_and_oracle(track,tag):
    env=gym.make(tag,render_mode="ansi")
    check_env(env.unwrapped)
    for seed in (38,43,79):
        obs,info=env.reset(seed=seed)
        assert env.observation_space.contains(obs) and info=={}
        t=table_from_obs(obs)
        history=()
        while True:
            expected=prove(t,history)
            live=t.survivors(history)
            m=t.m
            j=Oracle(t).choose(int(obs["remaining"][0]),live)
            if j is None and track=="select":
                j=next(iter(t.splitters(live)))
            if j is None:
                op=m+["identified","ambiguous","unresolved"].index(expected.verdict)
            else:
                op=j
            assert env.unwrapped.action_masks()[op]
            action=op
            if track=="submit":
                action=np.array([op]+[int(i in expected.candidates) for i in range(t.n)]+
                                [m if expected.separator is None else expected.separator])
            obs,reward,done,trunc,info=env.step(action)
            assert not trunc and env.observation_space.contains(obs)
            if j is not None:history+=((j,int(obs["readings"][j])),)
            if done:
                assert reward==float(prove(t,history).verdict!="unresolved")
                assert info["spent"]==len(history)
                break
        with pytest.raises(RuntimeError):
            env.step(action)
    env.close()


@pytest.mark.parametrize("track",["submit","verdict","select"])
def test_bad_actions_terminate(track):
    env=ProbeEnv(track=track)
    env.reset(seed=13)
    action=env.action_space.sample()
    if track=="submit":action[0]=0
    else: action=0
    assert not env.step(action)[2]
    assert not env.action_masks()[0]
    _,r,term,trunc,info=env.step(action)
    assert r==-1 and term and not trunc and not info["valid"]


def test_false_certainty():
    env=ProbeEnv(track="verdict")
    env.reset(seed=11)
    _,r,term,_,info=env.step(env.m)
    assert term and r==-1 and info["unjustified"]
    env.reset(seed=11)
    assert env.step(env.m+2)[1]==0
    env.reset(seed=11)
    assert env.step(env.m+1)[1]==-1

