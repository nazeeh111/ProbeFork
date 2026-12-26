"""The hidden-setting wire carries all possible worlds, never the sampled one."""

from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

import pytest

from examples.pipe_agent import choose, play
from probefork import UnknownEpisode, generate_placement
from probefork.protocol import message, serve


@pytest.fixture(scope="module")
def setups():
    pair = generate_placement(126000002, domain="optics", attempts=1)
    return [tuple(p.compile() for p in panels) for panels in pair.arrangements()]


def exchange(episode, commands):
    received = StringIO()
    outcome = serve(episode, StringIO("\n".join(commands)+"\n"), received)
    messages = [json.loads(v) for v in received.getvalue().splitlines()]
    assert all(row["protocol"] == "probefork/2" for row in messages)
    assert messages[-1] == dict(protocol="probefork/2", event="result", valid=outcome.valid,
                                reward=outcome.reward, unjustified=outcome.unjustified,
                                spent=outcome.spent)
    with pytest.raises(RuntimeError):
        episode.measure(0)
    return outcome, messages[:-1]


@pytest.mark.parametrize("target", ["specimen", "joint", "assisted"])
def test_agent_observes_only_public_data(setups, target):
    for tables in setups:
        first = set()
        for index in range(32):
            def make():
                return UnknownEpisode(tables, *divmod(index, 16), 3, target=target)

            trial = make()
            commands = []
            while True:
                packet = message(trial.observe())
                assert set(packet) == {"protocol", "event", "settings", "names", "target",
                                       "predictions", "history", "available", "remaining",
                                       "error_limit"}
                assert (packet["settings"], packet["names"], packet["target"]) == ((0, 1), 16, target)
                assert len(packet["predictions"]) == 32
                request = choose(packet)
                commands.append(json.dumps(request))
                if "measure" not in request:
                    break
                trial.measure(request["measure"])
            expected = trial.submit(trial.observe().prove())
            result, public = exchange(make(), commands)
            first.add(json.dumps(public[0]))
            assert result == expected and result.valid
        assert len(first) == 1


def test_same_record_different_claims(setups):
    purchases = [json.dumps({"measure": j}) for j in (1, 4, 2)]
    for side, tables in enumerate(setups):
        valid = dict(verdict="ambiguous", candidates=[1, 17 if side == 0 else 20])
        for target in ("joint", "assisted", "specimen"):
            episode = UnknownEpisode(tables, 0, 1, 3, target=target)
            outcome, packets = exchange(episode, purchases+[json.dumps({"report": valid})])
            assert packets[-1]["history"] == [[1, 1], [4, 0], [2, 0]]
            assert outcome.valid and outcome.reward == int(side == 0 or target != "specimen")
        for bad in ({"report": {"verdict": "identified", "candidates": [1]}},
                    {"setting": 0, "report": valid}, {"measure": 5}, {"target": "assisted"}):
            episode = UnknownEpisode(tables, 0, 1, 3, target="specimen")
            outcome, packets = exchange(
                episode, purchases+[json.dumps(bad), json.dumps({"report": valid})])
            assert not outcome.valid and outcome.reward == -1 and len(packets) == 4


def test_hidden_setting_subprocess_and_help():
    path = Path("examples/recorded/airfoil-uncertain.json")
    result = play(path, None, 4, unknown="specimen")
    assert result["protocol"] == "probefork/2" and result["valid"]
    cmd = [sys.executable, "-BS", "-m", "probefork", "interact"]
    usage = subprocess.check_output([*cmd, "--help"], text=True)
    assert "--unknown" in usage and "90%" in usage
    for bad in (("--one-error",), ("--arm", "right")):
        out = subprocess.run([*cmd, str(path), "--unknown", "joint", *bad],
                             input="", text=True, capture_output=True)
        assert out.returncode == 2 and out.stdout == ""
