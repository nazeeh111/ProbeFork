"""Reproduce the public panels and cross-check the standalone simulator with Python."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
import argparse
import json
import re
import subprocess
from pathlib import Path

from probefork.robust import collision, support
from probefork.diagnostics import coverage
from probefork.core import Panel, Report, indices, prove, verify
from probefork.domains import circuit, optics
from probefork.generate import Family, generate
from probefork.oracle import Oracle, joint_histogram
from probefork.objectives import LeafOracle
from probefork.rollout import Rollout
from probefork.selector import Selector

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"
PAGE = HERE / "index.html"
DATA = re.compile(
    r'(<script id="fixtures" type="application/json">\n)(.*?)(\n</script>)', re.DOTALL
)


def panels():
    """Each example shares the same public base across configurations."""
    for name in ("fork", "crossing", "information", "regret", "feature-tie", "same-rows", "switch"):
        arms = [
            Panel.from_dict(json.loads((EXAMPLES / "optics" / f"{name}-{side}.json").read_text()))
            for side in ("plus", "minus")
        ]
        if name == "feature-tie":
            a, b = [p.compile() for p in arms]
            assert a.columns == (598, 1176, 2272, 3840, 205)
            assert b.columns == (*a.columns[:-1], 181)
            for j in range(5):
                assert Selector(a).features(a.full, 3, j) == Selector(b).features(b.full, 3, j)
            assert [x.solved for x in Oracle(a).q(3)] == [5, 6, 5, 4, 5]
            assert [x.solved for x in Oracle(b).q(3)] == [5, 5, 6, 4, 5]
        yield name, 4 if name in {"fork", "crossing"} else 3, arms[0].compile().m - 1, arms
    # Identical bit tables implemented with a different physical mechanism.
    switch = Family.from_dict(json.loads((EXAMPLES / "circuit/switch.json").read_text()))
    switch.check()
    assert [a.compile() for a in arms] == [a.compile() for a in (switch.left, switch.right)]
    for name, family in (
        ("checker", switch),
        (
            "mux",
            Family.from_dict(json.loads((EXAMPLES / "circuit" / "mux.json").read_text())),
        ),
        ("parity", generate(500000, n=16, m=6, disjoint_at=3)),
    ):
        family.check()
        yield name, 3, family.slot, [family.left, family.right]


def fixture(arms: list[Panel], slot: int, budget: int) -> dict:
    changes = []
    bases = []
    for panel in arms:
        data = panel.as_dict()
        changes.append([data["probes"].pop(slot), data["invert"].pop(slot)])
        bases.append(data)
    assert bases[0] == bases[1]
    a, b = (p.compile() for p in arms)
    assert a.blocks == b.blocks
    assert joint_histogram(a) == joint_histogram(b)
    qa, qb = ([v.solved for v in Oracle(t).q(budget)] for t in (a, b))
    if tuple(a.columns) == (52506, 65068, 61488, 65472, 43673):
        assert qa == [4, 3, 2, 3, 4] and qb == [3, 3, 2, 3, 3]
    elif a.columns == (3095754, 3395340, 3944448, 4178160, 4194048, 3844774):
        assert b.columns == (*a.columns[:-1], 3839321)
        assert qa == [3, 3, 3, 3, 3, 4] and qb == [3] * 6
        assert [Oracle(t).fixed(budget)[0] for t in (a, b)] == [3, 3]
    else:
        assert all(x < max(qa) or y < max(qb) for x, y in zip(qa, qb, strict=True))
    return {"budget": budget, "slot": slot, "base": bases[0], "arms": changes}


def reference(panel: Panel, budget: int, *, all_states=True, moves=None) -> dict:
    p = panel.as_dict()
    model = optics if p["domain"] == "optics" else circuit
    signal = optics.intensity if model is optics else circuit.measure
    table = panel.compile()
    oracle = Oracle(table)
    assert all(panel.read(i, j) == table.read(i, j) for i in range(table.n) for j in range(table.m))

    def values(v):
        return [v.solved, -v.neg_cost]

    def base(live, k):
        return moves[str(live * (budget + 1) + k)]

    improve = Rollout(table, base)

    @lru_cache(maxsize=None)
    def simulate(s, k):
        j = improve.choose(s, k)
        if j is None:
            return [0 if table.splitters(s) else s.bit_count(), 0, None]
        hi = s & table.columns[j]
        a, b = simulate(hi, k - 1), simulate(s ^ hi, k - 1)
        return [a[0]+b[0], a[1]+b[1]+s.bit_count(), j]

    # One representative history for each live set and remaining budget.
    # Non-splitting actions are legal and consume a bit too.
    queue = [()]
    states = {}
    entropy = LeafOracle(table, "entropy")
    size = LeafOracle(table, "size")
    while queue:
        history = queue.pop()
        s = table.survivors(history)
        left = budget - len(history)
        key = (s, left)
        if key in states:
            continue
        ids = indices(s)
        proof = prove(table, history)
        reports = [Report("identified", ids), Report("ambiguous", ids)]
        reports.extend(Report("unresolved", ids, j) for j in range(table.m))
        witness = collision(table, history)
        states[key] = {
            "rollout": simulate(s, left) if moves is not None else None,
            "tolerance": {
                "possible": indices(support(table, history).possible),
                "collision": asdict(witness) if witness else None,
            },
            "history": history,
            "live": s,
            "candidates": ids,
            "splitters": table.splitters(s),
            "verdict": proof.verdict,
            "valid": [verify(table, history, r, budget=budget) for r in reports],
            "choice": oracle.choose(left, s),
            "value": values(oracle.value(left, s)),
            "q": [values(v) for v in oracle.q(left, s)] if left else [],
        }
        if left and all_states:
            used = {j for j, _ in history}
            for j in range(table.m):
                if j not in used:
                    for bit in {table.read(i, j) for i in ids}:
                        queue.append((*history, (j, bit)))
    return {
        "signals": [[signal(p["apparatus"], h, q) for q in p["probes"]] for h in p["hypotheses"]],
        "rows": table.rows(),
        "columns": table.columns,
        "groups": table.blocks,
        "minimum": oracle.minimum_depth(),
        "coverage": [{k:v for k,v in row.items() if k!="witness"} for row in coverage(table,budget)["rows"]],
        "objectives": [
            [
                oracle.fixed(b)[0],
                oracle.value(b).solved,
                oracle.best_guesses(b),
                entropy.per_row(entropy.solve(b)[0]),
                size.per_row(size.solve(b)[0]),
            ]
            for b in range(budget + 1)
        ],
        "states": list(states.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="replace only the inline panel data")
    args = parser.parse_args()
    inputs = list(panels())
    data = {name: fixture(arms, slot, b) for name, b, slot, arms in inputs}
    html = PAGE.read_text(encoding="utf-8")
    embedded = DATA.findall(html)
    assert len(embedded) == 1, "Missing or duplicated fixture block"
    if args.refresh:
        payload = json.dumps(data, separators=(",", ":"), sort_keys=True)
        assert "<" not in payload
        updated = DATA.sub(lambda m: m[1] + payload + m[3], html)
        if updated != html:
            PAGE.write_text(updated, encoding="utf-8")
    actual = DATA.search(PAGE.read_text(encoding="utf-8"))
    assert json.loads(actual[2]) == data, "Panel data changed. Inspect and run with --refresh."
    expected = {}
    matches = re.findall(r'<script id="choices" type="application/json">\s*(.*?)\s*</script>', html, re.S)
    assert len(matches) == 1
    choices = json.loads(matches[0])
    for name, b, _, arms in inputs:
        base = Panel.from_dict(data[name]["base"])
        expected[name] = [reference(p, b, moves=m) for p,m in zip(arms, choices[name], strict=True)] + [reference(base, b, all_states=False)]
    subprocess.run(
        ["node", str(HERE / "check.mjs")],
        input=json.dumps(expected, separators=(",", ":")),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
