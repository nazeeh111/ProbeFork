"""Optimize and replay every public feedback view on each archived pair.

Run from the root with Python 3.11+. Evaluation uses only the standard
library. Each decision depends on the full allowed messages, indexed
readings and possible models. All actions are saved, including stops.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from gzip import compress, open as gzopen
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator

from probefork import BlindEpisode, FeedbackOracle, Oracle, Table, blind_action
from probefork.feedback import VIEWS
from probefork.generate import Family
from probefork.profiles import _named_records, _records
from probefork.realize import _decode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
PLAN = "c3caecc88a5c9ae1e2098f4fc4918525ddb3cd8e9c225e67dba4a6f7db89ea11"
PANELS = {
    name: spec["count"]
    for name, spec in json.loads((HERE.parent / "test.json").read_text()).items()
    if spec["kind"] in ("paired", "stress")
}
FOLLOW = {
    "new-" + name: spec["count"]
    for name, spec in json.loads((HERE.parent / "incidence" / "cohorts.json").read_text()).items()
}
CENSUS = {"five": 3338, "six": 150}
COUNTS = {**PANELS, **FOLLOW, **CENSUS}
FILES = {
    **{k: RESULTS / "datasets" / (k + ".jsonl.gz") for k in PANELS},
    **{k: RESULTS / "incidence" / "data" / (k[4:] + ".jsonl.gz") for k in FOLLOW},
    "five": ROOT / "probefork/data/strict.tsv.gz",
    "six": ROOT / "probefork/data/named.tsv.gz",
}


def require(ok, *details):
    if not ok:
        raise ValueError(*details)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plan():
    require(digest(HERE / "PROTOCOL.md") == PLAN, "study plan changed")
    require(len(PANELS) == 9 and len(FOLLOW) == 3, "incomplete inputs")
    require(tuple(VIEWS) == ("raw", "mask", "counts", "known"), "channel order")


@dataclass(frozen=True)
class Menu:
    label: str
    frequency: int
    tables: tuple[Table, Table]


def menus(key) -> Iterator[Menu]:
    if key == "five":
        for i, (n, w, x, y) in enumerate(_records()):
            a, b = _decode(5, x), _decode(5, y)
            require(a.n == b.n == n and a.columns[:-1] == b.columns[:-1], "five-test alignment")
            yield Menu(f"five-{i}", w, (a, b))
    elif key == "six":
        for i, (n, w, *cols) in enumerate(_named_records()):
            a = Table(n, tuple(cols[:-2]))
            b = Table(n, (*cols[:-3], cols[-2]))
            yield Menu(f"six-{i}", w, (a, b))
    else:
        with gzopen(FILES[key], "rt", encoding="utf8") as data:
            for line in data:
                record = json.loads(line)
                family = Family.from_dict(record["family"])
                family.check()
                tables = family.left.compile(), family.right.compile()
                for arm, t in zip(("left", "right"), tables, strict=True):
                    require(t.n == record["n"] and list(t.columns) == record["columns"][arm],
                            "physical responses", record["id"], arm)
                yield Menu(record["id"], 1, tables)


def replay(menu, budget, solver, view):
    """Execute an entire optimal tree once per hidden setting and name.

    Policy memoization is keyed by the allowed record only. The terminal
    interpreter rechecks conclusive and unresolved claims in the actual arm.
    """
    total = solver.value(budget, view)
    policy = {}
    cost = solved = unique = 0
    paths = []
    for setting, table in enumerate(menu.tables):
        arm_paths = []
        for row in range(table.n):
            env = BlindEpisode(*menu.tables, setting, row, budget, view=view)
            while True:
                state = env.observe()
                key = state.history, state.messages
                if key not in policy:
                    policy[key] = blind_action(state, solver)
                answer = env.step(policy[key])
                if answer is not None:
                    break
            proof, score = answer
            history = env.observe().history
            require(score.valid and row in proof.candidates and not score.unjustified,
                    "evidence", menu.label, setting, row)
            spent = len(history)
            require(score.spent == spent <= budget, "test count")
            unique += int(proof.verdict == "identified")
            solved += score.reward
            cost += spent
            live = sum(1 << r for r in proof.candidates)
            arm_paths.append([[j for j, _ in history], live, score.reward])
        paths.append(arm_paths)
    require((solved, cost) == (total.solved, -total.neg_cost), "wrong policy", menu.label, view)
    return dict(won=solved, unique=unique, tests=cost, paths=paths)


def evaluate(menu, budget):
    a, b = menu.tables
    require(a.blocks == b.blocks, "unequal resolution", menu.label)
    planner = FeedbackOracle(a, b, classes=True)
    scores = {v: replay(menu, budget, planner, v) for v in VIEWS}
    v = Oracle(a).value(budget) + Oracle(b).value(budget)
    require(v == planner.value(budget, "known"), "separate oracle disagreement")
    size = max(x.bit_count() for x in a.blocks)
    for previous, following in zip(VIEWS, VIEWS[1:]):
        s, t = scores[previous], scores[following]
        require((s["won"], -s["tests"]) <= (t["won"], -t["tests"]), "information order")
    if budget == 3:
        gain = scores["counts"]["won"] - scores["mask"]["won"]
        require(Fraction(gain, 2*a.n) <= Fraction(size, 2*(size+3)), "mask bound")
    return dict(
        menu=menu.label, weight=menu.frequency, n=a.n, m=a.m, largest_class=size,
        budget=budget, scores=scores,
    )


def rows(key):
    seen = set()
    weights = 0
    for i, menu in enumerate(menus(key)):
        require(menu.label not in seen and menu.frequency > 0, "duplicate identifier or zero weight")
        seen.add(menu.label)
        weights += menu.frequency
        for budget in ((3,) if key in CENSUS else (3, 4)):
            yield evaluate(menu, budget)
        if (i+1) % 100 == 0:
            print(key, i+1, flush=True)
    expected = {"five": 356352, "six": 1520640}.get(key, COUNTS[key])
    require((len(seen), weights) == (COUNTS[key], expected), "incomplete catalog")


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def run(folder: Path, selected=None, check=False):
    plan()
    path = folder / "paths"
    if not check:
        path.mkdir(parents=True, exist_ok=True)
    for key in selected or COUNTS:
        file = path / f"{key}.jsonl.gz"
        data = (canonical(dict(source=digest(FILES[key]), protocol=PLAN, cohort=key)) + "\n")
        data += "".join(canonical(row) + "\n" for row in rows(key))
        if check or file.exists():
            with gzopen(file, "rt", encoding="utf8") as f:
                require(f.read() == data, "archive mismatch", key)
        else:
            pending = file.with_suffix(".partial")
            with pending.open("xb") as f:
                f.write(compress(data.encode(), mtime=0))
            with gzopen(pending, "rt", encoding="utf8") as f:
                require(f.read() == data, "saved paths", key)
            pending.rename(file)
        print(key, "checked", COUNTS[key], digest(file), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cohorts", choices=COUNTS, nargs="+")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.folder, args.cohorts, args.check)
