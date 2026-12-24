"""Exercise the CLI as a separate process and try adversarial submissions."""

from io import StringIO
import json
from pathlib import Path

import pytest

from examples.pipe_agent import choose, play
from probefork import Episode, FaultEpisode, Report, Witness, prove, verify
from probefork.__main__ import play as reference
from probefork.protocol import message, serve
from probefork.realize import construction, realize
from tools.check_reader import model_check, ROOT, example

PAIR = realize(construction("information"), "aperture")


def exchange(run, requests):
    output = StringIO()
    source = StringIO("\n".join(requests) + "\n")
    result = serve(run, source, output)
    lines = [json.loads(line) for line in output.getvalue().splitlines()]
    assert lines[-1]["event"] == "result"
    assert lines[-1]["reward"] == result.reward
    assert lines[-1]["spent"] == len(lines) - 2
    with pytest.raises(RuntimeError):
        run.measure(0)
    return result, lines


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "null",
        "[]",
        "1",
        "{",
        '{"measure":true}',
        '{"measure":1.0}',
        '{"measure":-1}',
        '{"measure":8}',
        '{"history":[],"measure":0}',
        '{"measure":0,"measure":1}',
        '{"report":{"verdict":"identified","candidates":[0]}}',
        '{"report":{"verdict":"identified","candidates":[0],"candidates":[1]}}',
        '{"report":{"verdict":"unresolved","separator":true,"candidates":[]}}',
        '{"measure":1,"report":{}}',
        '{"measure":0,"hidden":0}',
        "[" * 2000,
    ],
)
def test_illegal_requests_are_terminal(payload):
    result, lines = exchange(Episode(PAIR.left, 0, 3), [payload, '{"measure":1}'])
    assert result.reward == -1 and not result.valid and len(lines) == 2


def test_measurement_and_observation_equivalence():
    obs = []
    for truth in range(16):
        result, lines = exchange(Episode(PAIR.left, truth, 1), ['{"measure":0}', '{"measure":0}'])
        assert result.spent == 1 and result.reward == -1
        obs.append(lines[:2])
    assert len({json.dumps(x[0]) for x in obs}) == 1
    assert len({json.dumps(x[1]) for x in obs}) == 2
    assert all(not x[-1]["available"] for x in obs)
    assert set(obs[0][0]) == {
        "protocol",
        "event",
        "predictions",
        "history",
        "remaining",
        "available",
        "error_limit",
    }


def test_external_agent_with_and_without_error():
    for t in (PAIR.left, PAIR.right):
        for row in range(16):
            for noise in (False, True):
                make = lambda: FaultEpisode(t, row, 3, flip=0) if noise else Episode(t, row, 3)
                run = make()
                commands = []
                while True:
                    obs = run.observe()
                    action = choose(message(obs))
                    commands.append(json.dumps(action))
                    if "measure" not in action:
                        break
                    run.measure(action["measure"])
                result, _ = exchange(make(), commands)
                assert result.valid and result.reward in (0, 1)
    for noise in (False, True):
        assert play(Path("examples/circuit/mux.json"), "right", 3, noise)["valid"]


def test_reader_export_and_one_step_failure():
    result = model_check(ROOT)
    assert len(result["certificates"]) == 12
    _, panel = example(ROOT / "results")
    t = panel.compile()
    actor = Witness()
    hist = ((12, 1),)
    assert actor.width == 13
    with pytest.raises(ValueError):
        actor.read(t, hist)
    assert prove(t, hist) == Report("identified", (6,))
    assert not verify(t, hist, actor.read(t, hist, allow_extrapolation=True), budget=1)
    with pytest.raises(ValueError):
        actor(FaultEpisode(PAIR.left, 0, 2).observe())


def test_learning_is_separate_from_grading():
    for t in (PAIR.left, PAIR.right):
        for row in range(16):
            for budget in (0, 1, 2, 3):
                result = reference(t, "learned", budget, row, reader="witness")
                assert result["result"]["valid"]
                assert result == reference(t, "learned", budget, row)
    with pytest.raises(ValueError):
        reference(PAIR.left, "robust", 3, 0, reader="witness")
