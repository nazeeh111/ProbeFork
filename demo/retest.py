"""Check the offline flag experiment against the package, physical panels and CLI."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict
from itertools import combinations, product
from pathlib import Path
from random import Random

from probefork import FlagChallenge, RetestEpisode, RetestView

HERE = Path(__file__).resolve().parent


def trials():
    """The first seven draws exactly match the CLI stream at every displayed budget."""
    result = []
    for seed in range(128):
        rng = Random(seed)
        draws = "".join(str(rng.randrange(2)) for _ in range(7))
        result.append([rng.randrange(2), rng.randrange(64), draws])
    return result


def responses(k):
    device = FlagChallenge(k)
    rows = [
        [[device.read(i, j, s) for j in range(device.width)] for i in range(device.names)]
        for s in range(3)
    ]
    if k == 2:
        for kind in ("circuit", "grating"):
            for side, family in enumerate(device.families(kind)):
                for version, panel in ((0, family.left), (side + 1, family.right)):
                    if [list(row) for row in panel.compile().rows()] != rows[version]:
                        raise ValueError(f"{kind} disagrees with flag description")
    return rows


def reachable(rows, redraw):
    """Exhaust k=2 through budget 5, grouping reorderings of the ordinary tests.

    Ordinary measurements consume no setting draws, so sorting them ahead of
    the sensor subsequence preserves all likelihoods and next legal choices.
    """
    e = len(rows[0][0]) - 1
    histories = []
    for n in range(6):
        for tests in combinations(range(e), n):
            for t in range(6 - n):
                masses = {}
                for side, arm in enumerate(rows[1:]):
                    for base, other in zip(rows[0], arm, strict=True):
                        h = tuple((j, base[j]) for j in tests)
                        draws = t if redraw else min(t, 1)
                        for settings in product((base[e], other[e]), repeat=draws):
                            word = settings if redraw else settings * t
                            record = h + tuple((e, b) for b in word)
                            masses.setdefault(record, [0, 0])[side] += 1
                for record, counts in masses.items():
                    options = []
                    total = len(rows[0]) << (t if redraw else min(t, 1))
                    for budget in range(max(3, len(record)), 6):
                        view = RetestView(2, budget, redraw, record, "flags")
                        report = view.prove()
                        if list(report.counts) != counts or report.denominator != total:
                            raise ValueError("setting enumeration disagrees with package")
                        options.append([budget, report.verdict, view.choose()])
                    histories.append([record, counts, total, options])
    return histories


def replay(k, budget, redraw, cases):
    start = RetestView(k, budget, redraw, design="flags")
    adaptive, fixed = start.optima()

    def rates(value):
        return {"identified": float(value.identified), "guessing": float(value.guessing)}

    plans = {"adaptive": rates(adaptive), "fixed": [dict(tests=t, **rates(v)) for v, t in fixed]}
    runs = []
    for side, row, draws in cases:
        settings = tuple(map(int, draws[:budget]))
        game = RetestEpisode(
            k,
            budget,
            "AB"[side],
            row % start.challenge.names,
            settings,
            redraw=redraw,
            design="flags",
        )
        obs = game.observe()
        while (j := obs.choose()) is not None:
            obs = game.measure(j)
        report = obs.prove()
        result = game.submit(report)
        if not result.valid or result.spent != len(obs.history):
            raise ValueError("invalid replay")
        runs.append([obs.history, asdict(report), result.reward])
    return {"k": k, "budget": budget, "redraw": redraw, "plans": plans, "runs": runs}


def cli(cases):
    side, row, _ = cases[10]
    args = [
        "-m",
        "probefork",
        "retest",
        "--design",
        "flags",
        "--order",
        "3",
        "--budget",
        "6",
        "--arrangement",
        "AB"[side],
        "--row",
        str(row % 32),
        "--seed",
        "10",
    ]
    raw = subprocess.check_output([sys.executable, "-BS", *args], text=True)
    return ["python " + " ".join(args), json.loads(raw)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="refresh the 128 replay seeds")
    args = parser.parse_args()
    cases = trials()
    path = HERE / "retest.html"
    original = path.read_text()
    tag = '<script type="application/json" id="seeds">'
    text, count = re.subn(
        re.escape(tag) + r".*?</script>",
        tag + json.dumps(cases, separators=(",", ":")) + "</script>",
        original,
        flags=re.DOTALL,
    )
    if count != 1:
        raise ValueError("expected exactly one seed table")
    if text != original:
        if not args.refresh:
            raise ValueError("stale replay seeds")
        path.write_text(text)
    rows = [responses(k) for k in (2, 3, 4)]
    oracle = {
        "seeds": cases,
        "rows": rows,
        "cli": cli(cases),
        "states": [reachable(rows[0], mode) for mode in (False, True)],
        "runs": [
            replay(k, k + extra, mode, cases)
            for k in (2, 3, 4)
            for mode in (False, True)
            for extra in (1, 2, 3)
        ],
    }
    subprocess.run(
        ["node", str(HERE / "retest.mjs")],
        check=True,
        text=True,
        input=json.dumps(oracle, separators=(",", ":")),
    )


if __name__ == "__main__":
    main()
