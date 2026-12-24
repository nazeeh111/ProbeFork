"""A measurement agent written against the public wire protocol only.

From a checkout, run python examples/pipe_agent.py examples/circuit/mux.json
with ProbeFork installed or its source root as the working directory.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def choose(obs):
    """Balance the surviving rows. Report all feasible explanations."""
    rows = obs["predictions"]
    live = [
        i
        for i, w in enumerate(rows)
        if sum(int(w[j]) != bit for j, bit in obs["history"]) <= obs["error_limit"]
    ]
    if not live:
        raise ValueError("no explanation")
    cuts = {j: sum(rows[i][j] == "1" for i in live) for j in range(len(rows[0]))}
    split = [j for j, v in cuts.items() if 0 < v < len(live)]
    legal = [j for j in obs["available"] if j in split or obs["error_limit"]]
    if split and legal:
        pick = max(legal, key=lambda j: min(cuts[j], len(live) - cuts[j]))
        return {"measure": pick}
    claim = "identified" if len(live) == 1 else "unresolved" if split else "ambiguous"
    return {
        "report": {"verdict": claim, "candidates": live, "separator": split[0] if split else None}
    }


def play(path, arm, budget, one_error=False):
    cmd = [
        sys.executable,
        "-m",
        "probefork",
        "interact",
        str(path),
        "--arm",
        arm,
        "--budget",
        str(budget),
    ]
    if one_error:
        cmd.append("--one-error")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        result = None
        for line in proc.stdout:
            obs = json.loads(line)
            if obs["protocol"] != "probefork/1":
                raise ValueError("incompatible protocol")
            if obs["event"] == "result":
                result = obs
                break
            action = choose(obs)
            print(json.dumps(action, separators=(",", ":")), file=proc.stdin, flush=True)
        if proc.wait() != 0 or result is None:
            raise RuntimeError("referee failed")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("--arm", default="left")
    p.add_argument("--budget", type=int, default=3)
    p.add_argument("--one-error", action="store_true")
    args = p.parse_args()
    print(json.dumps(play(args.panel, args.arm, args.budget, args.one_error), indent=2))
