"""Regenerate the public CLI records, including charge-optimal policies."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from probefork import Mixture, MixturePlanner

from . import require


RELEASE = Path(__file__).resolve().parents[2] / "results" / "mixture"


def cases():
    for boundary in ("distance", "union"):
        for arm in ("left", "right"):
            options = ["--arm", arm, "--seed", "17", "--policy", "optimal"]
            if boundary == "union":
                options.append("--compact")
            yield f"{boundary}-{arm}", options
    yield "ambiguity", ["--arm", "base", "--name", "2", "--budget", "37", "--policy", "entropy"]
    yield "identification", ["--arm", "left", "--name", "137438953447"]
    yield "unresolved", ["--arm", "right", "--seed", "17"]


def validate(data):
    m = Mixture(data["order"], data["arm"], data["threshold"], data["compact"])
    name = data["replay_name"]
    require(m.n == data["candidates"] and m.contains(name), "invalid specimen")
    require(m.m == data["tests"] and data["mode"] == "grating", "wrong optical menu")
    transcript = data["history"]
    require(all(m.read(name, j) == bit for j, bit in transcript), "optical prediction mismatch")
    report = m.prove(transcript)
    require(m.verify(transcript, report, budget=data["budget"]), "invalid report")
    require(json.loads(json.dumps(asdict(report))) == data["report"], "wrong certificate")
    success = int(report.verdict != "unresolved")
    require(data["result"] == dict(
        valid=True, spent=len(transcript), unjustified=False, reward=success,
    ), "wrong outcome")
    if data["policy"] == "optimal":
        v = MixturePlanner(m).maximum(data["budget"])
        require(v == data["optimal_count"] == max(data["root_counts"].values()), "wrong count")
        require(0 < data["total_purchases"] <= m.n * data["budget"], "charge bounds")
    return report.verdict


def run(folder, *, check=False, quick=False):
    if check or quick:
        require({p.name for p in folder.iterdir()} == {s + ".json" for s, _ in cases()}, "files")
    else:
        folder.mkdir(exist_ok=True, parents=True)
    for label, args in cases():
        file = folder / (label + ".json")
        if quick:
            data = json.loads(file.read_bytes())
        else:
            cmd = [sys.executable, "-BS", "-m", "probefork", "mixture", "--order", "34", "--grating"]
            raw = subprocess.check_output(cmd + args, cwd=RELEASE.parent.parent)
            data = json.loads(raw)
            validate(data)
            if check or file.exists():
                require(file.read_bytes() == raw, f"changed transcript at {label}")
            else:
                with file.open("xb") as f:
                    f.write(raw)
        verdict = validate(data)
        print(label, verdict, data["report"]["size"], data.get("total_purchases"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=RELEASE)
    p.add_argument("--check", action="store_true", help="replay and require all files present")
    p.add_argument("--quick", action="store_true", help="check reports and maxima only")
    flags = p.parse_args()
    run(flags.folder, check=flags.check, quick=flags.quick)
