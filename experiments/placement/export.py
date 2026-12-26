"""Ship the first Plan seed as JSON and replay the portable decisions and proofs.

Uses NumPy only to read the experiment records. The installed policy, verifiers
and oracles themselves need only the Python standard library.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from probefork import Table, UnknownEpisode, UnknownOracle, Utility

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT/"probefork/data/utility.json"
STUDY = ROOT/"results/placement"
SEED = 26001


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def require(ok, *message):
    if not ok:
        raise ValueError(*message)


def extract(folder, seed=SEED):
    stem = f"plan-{seed}"
    f = folder/"fit"/(stem+".npz")
    meta = json.loads((folder/"reports"/(stem+".json")).read_bytes())
    cfg = meta["config"]
    require(cfg["seed"] == seed and cfg["mode"] == "plan", "wrong fit")
    require(meta["fit"] == digest(f), "weight mismatch")
    with np.load(f, allow_pickle=False) as archive:
        require(set(archive.files) == {"weight", "bias"}, "expected scalar head")
        weights = [*archive["weight"][0].tolist(), archive["bias"].item()]
    rule = Utility(*weights).sign
    return dict(version=1, seed=seed, policy="plan", weights=weights, settings=rule.limit(),
                fit=meta["fit"], protocol=cfg["protocol"])


def choices(columns, priority, utility):
    menus = tuple(Table(16, tuple(map(int, x))) for x in columns)
    root = UnknownEpisode(menus, 0, 0, 3, target="specimen").observe()
    agent = utility.planner(root, priority=map(int, priority))
    return menus, root, agent


def check_masks(planner, masks):
    # Reconstruct all nonempty cells, including those off the deployed path.
    i = cells = 0
    for d in range(3):
        for tests in combinations(range(7), d):
            for word in range(1 << d):
                live = planner.table.full
                for position, j in enumerate(tests):
                    col = planner.table.columns[j]
                    live &= col if (word >> position) & 1 else ~col
                if live:
                    branches = tuple(planner._branches(live, 3-d))
                    values = {j: round(1e6*x) for j, x in branches}
                    best = max(values.values(), default=None)
                    winners = sum(1 << j for j, x in values.items() if x == best)
                    require(winners == int(masks[i]), "different maximizers", d, word, tests)
                    cells += 1
                else:
                    require(not masks[i], "action at empty history")
                i += 1
    require(i == len(masks), "decision inventory")
    return cells


def cases(folder, key, utility, seed=SEED):
    stem = f"plan-{seed}"
    file = folder/f"deployment/{key}.npz"
    manifest = json.loads((folder/"evaluation.json").read_bytes())
    require(digest(file) == manifest["archives"][f"deployment/{key}.npz"], "archive hash")
    with np.load(file, allow_pickle=False) as raw:
        roster = raw["roster"].tolist()
        require(roster == manifest["labels"] and roster.count(stem) == 1, "missing policy")
        index = roster.index(stem)
        columns, priority = raw["columns"], raw["priority"]
        count = int(raw["maximizers"].shape[0])
        masks = raw["maximizers"][index-len(roster)+count]
        traces = {k: raw[k][index] for k in ("actions", "live", "spent", "specimen")}
    cells = trials = wins = purchases = 0
    for i, block in enumerate(columns):
        menus, root, agent = choices(block, priority[i], utility)
        cells += check_masks(agent, masks[i])
        if utility.sign.counterexample(2) is None:
            expected = UnknownOracle.from_observation(root)
            verified = utility.sign.planner(root)
            require(verified.value(3) == expected.value(3) and verified.q(3) == expected.q(3),
                    "thresholded action values", key, i)
        for w in range(32):
            case = UnknownEpisode(menus, w//16, w % 16, 3, target="specimen")
            obs, node = case.observe(), 0
            while obs.remaining:
                j = agent.choose(obs.remaining, obs.live)
                require((-1 if j is None else j) == traces["actions"][i, node], "action")
                if j is None:
                    break
                obs = case.measure(j)
                node = 2*node+1+obs.history[-1][1]
            verdict = case.submit(obs.prove())
            require(verdict.valid and verdict.reward == traces["specimen"][i, w]
                    and verdict.spent == traces["spent"][i, w]
                    and obs.live == traces["live"][i, w], "replay", key, i, w)
            trials += 1
            purchases += verdict.spent
            wins += verdict.reward
    return dict(arrangements=len(columns), decisions=cells, trials=trials,
                wins=wins, purchases=purchases)


def run(folder, *, check):
    result = extract(folder)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if not check and not FILE.exists():
        with FILE.open("x", encoding="utf8") as stream:
            stream.write(text)
    require(FILE.read_text(encoding="utf8") == text, "packaged policy drift")
    model = Utility.shipped()
    require(model == Utility(*result["weights"]), "export round trip")
    print("Packaged utility", result, flush=True)
    results = {}
    for key in ("aperture", "phase", "homometry", "rewire", "adder"):
        results[key] = cases(folder, key, model)
        print(key, results[key], flush=True)
    require(sum(r["trials"] for r in results.values()) == 53248, "missing worlds")
    path = folder/"portable.json"
    expected = json.dumps(results, indent=2, sort_keys=True)+"\n"
    if not check and not path.exists():
        with path.open("x", encoding="utf8") as stream:
            stream.write(expected)
    require(path.read_text(encoding="utf8") == expected, "portable receipt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=STUDY)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    run(options.folder, check=options.check)
