"""Exercise the packaged controller on a common chip with six input settings.

This optional integration check imports the package. The main codereplay
enumerator, planner, encoder and result verifier are independent of it.
"""

import argparse

from probefork import BatchMargins, Clarification, Episode, Oracle, Panel, Table, prove
from probefork.realize import circuit

from .policy import SETS, panel
from .tables import require
from .trees import counts


def instruments(h):
    for even in SETS:
        words = panel(h, even)
        table = Table(len(words), tuple(counts(words, j) for j in range(h + 3)))
        device, inputs = circuit(table)
        p = Panel.from_dict(dict(**device, probes=inputs, invert=[0] * table.m))
        require(p.compile() == table, "incorrect realization")
        yield p


def run(h, verilog):
    devices = tuple(instruments(h))
    specs = [p.as_dict() for p in devices]
    require(all(s["apparatus"] == specs[0]["apparatus"] for s in specs), "chip changed")
    require(all(s["hypotheses"] == specs[0]["hypotheses"] for s in specs), "faults changed")
    changed = [
        j for j in range(h + 3) if any(s["probes"][j] != specs[0]["probes"][j] for s in specs)
    ]
    require(changed == [h - 2], "expected one variable input")
    tables = [p.compile() for p in devices]
    openings = [Oracle(t).q(h) for t in tables]
    require(len(set(openings)) == 1, "opening prices")
    n = 1 << h
    expected = [(n, h * n)] * (h - 1) + [(n // 2, (2 * h + 3) * n // 4)] * 4
    require([(v.solved, -v.neg_cost) for v in openings[0]] == expected, "opening formulas")
    if verilog:
        from tools.verilog_replay import _simulate

        for expected, rows in zip(tables, _simulate(specs), strict=True):
            require(expected.rows() == tuple(map(tuple, rows)), "circuit mismatch")
    trials = 0
    for r in range(h - 1):
        reports = [BatchMargins.collect(t, h, resolution=r)[0] for t in tables]
        require(len(set(reports)) == 1, "public summaries")
        problem = Clarification(reports[0])
        require(len(problem.family.supports) == 6, "support family")
        require(not problem.solve("openings").questions, "opening bits")
        require(len(problem.solve("policy").questions) == 2, "policy bits")
        code = problem.solve("joint")
        require(len(code.questions) == 2, "joint bits")
        require(any(len(obstruction) >= 3 for obstruction in code.conflicts), "missing obstruction")
        for device, table in zip(devices, tables, strict=True):
            actor = code.read(code.send(table))
            require(actor.openings == openings[0], "decoded prices")
            for row in range(table.n):
                experiment = Episode(device, row, h)
                obs = experiment.observe()
                while (j := actor.choose(obs.history)) is not None:
                    obs = experiment.measure(j)
                verdict = experiment.submit(prove(obs.table, obs.history))
                require(verdict.reward == 1 and verdict.spent == h, "trial", h, row)
                trials += 1
    return trials, sum(t.n * t.m for t in tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verilog", action="store_true", help="also run Icarus Verilog")
    opts = parser.parse_args()
    trials, cells = zip(*(run(h, opts.verilog) for h in range(3, 6)), strict=True)
    print(f"{sum(trials)} optimal episodes, {sum(cells)} response checks, Icarus={opts.verilog}")
