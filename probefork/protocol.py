"""One self-contained episode per JSON Lines stream, for external policies."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import TextIO

from .core import Episode, Observation, Report, Result
from .fault import FaultEpisode, FaultObservation
from .unknown import UnknownEpisode, UnknownObservation

PROTOCOL = "probefork/1"
SETTINGS_PROTOCOL = "probefork/2"
MAX_ACTION = 1_000_000


def _one_of_each(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate field")
    return obj


def parse_action(line: str) -> int | Report:
    """Reject duplicate keys, implicit conversions and hidden-state substitutions."""
    if len(line) > MAX_ACTION:
        raise ValueError("action too long")
    obj = json.loads(line, object_pairs_hook=_one_of_each)
    if type(obj) is not dict:
        raise ValueError("expected one action")
    if set(obj) == {"measure"} and type(obj["measure"]) is int:
        return obj["measure"]
    if set(obj) != {"report"} or type(obj["report"]) is not dict:
        raise ValueError("expected a report or measurement")
    raw = obj["report"]
    if (
        set(raw) not in ({"verdict", "candidates"}, {"verdict", "candidates", "separator"})
        or type(raw["candidates"]) is not list
        or type(raw["verdict"]) is not str
    ):
        raise ValueError("unexpected report fields")
    return Report(raw["verdict"], tuple(raw["candidates"]), raw.get("separator"))


def message(obs: Observation | FaultObservation | UnknownObservation) -> dict:
    """Send public evidence, never the true row or the sampled setting."""
    out = dict(
        protocol=PROTOCOL,
        event="observe",
        predictions=["".join(map(str, row)) for row in obs.table.rows()],
        history=obs.history,
        available=obs.available,
        remaining=obs.remaining,
        error_limit=int(isinstance(obs, FaultObservation)),
    )
    if isinstance(obs, UnknownObservation):
        out.update(protocol=SETTINGS_PROTOCOL, settings=obs.settings, names=obs.names,
                   target=obs.target)
    return out


def serve(episode: Episode | FaultEpisode | UnknownEpisode, source: TextIO, sink: TextIO) -> Result:
    """Emit one observation, then consume one action. No second attempt after grading."""

    def emit(data):
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=sink, flush=True)

    while True:
        obs = episode.observe()
        packet = message(obs)
        emit(packet)
        try:
            action = parse_action(source.readline(MAX_ACTION + 1))
            if type(action) is int and action not in obs.available:
                raise ValueError("illegal query")
        except (TypeError, ValueError, RecursionError):
            # Close even on malformed input. The referee owns the transcript.
            result = episode.submit(Report("unresolved", ()))
            break
        if type(action) is Report:
            result = episode.submit(action)
            break
        episode.measure(action)
    emit(dict(protocol=packet["protocol"], event="result", **asdict(result)))
    return result
