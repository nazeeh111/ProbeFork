"""Check the offline lab against every exact opening and all 640 replay paths."""

import json
from pathlib import Path
import subprocess

from probefork import BatchMargins, Clarification, Oracle, clarification_panels
from tools.codecheck.audit import support


def words(table):
    return [sum(x << j for j, x in enumerate(row)) for row in table.rows()]


def reference():
    panels = clarification_panels(compact=True)
    physical = [panel.compile() for panel in panels]
    optical = [support(t) for t in physical]
    report, _ = BatchMargins.collect(physical[0], 3, resolution=0)
    case = Clarification(report)
    minimum = case.solve("joint")
    tables = physical + [t for t in case.family.tables() if support(t) not in optical]
    if len(tables) != 8 or len(minimum.questions) != 4:
        raise ValueError("public summary changed")

    records = []
    for table in tables:
        planner = Oracle(table)
        best = planner.value(3)
        forced = planner.q(3)
        roots = [[q.solved, -q.neg_cost] for q in forced]
        traces = []
        for j in range(5):
            by_row = []
            for i in range(16):
                history = [(j, table.read(i, j))]
                while len(history) < 3:
                    live = table.survivors(tuple(history))
                    k = planner.choose(3-len(history), live)
                    if k is None:
                        break
                    history.append((k, table.read(i, k)))
                live = table.survivors(tuple(history))
                names = [k for k in range(16) if live >> k & 1]
                by_row.append(dict(path=history, live=names,
                                   separator=next(iter(table.splitters(live)), None)))
            traces.append(by_row)
        records.append(dict(words=words(table), roots=roots, traces=traces,
                            best=[best.solved, -best.neg_cost],
                            message=minimum.send(table),
                            starts=[j for j in range(5) if forced[j] == best]))
    apertures = panels[0].as_dict()["hypotheses"]
    geometry = [sorted((x, y) for x, y, w in t["sites"] if w == 1) for t in apertures]
    return dict(records=records, geometry=geometry)


if __name__ == "__main__":
    checker = Path(__file__).with_suffix(".mjs")
    subprocess.run(["node", str(checker)], input=json.dumps(reference()), text=True, check=True)
