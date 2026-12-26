"""After independent reconstruction, compare the package's optional-stop values."""

from __future__ import annotations

import csv
from io import StringIO

from . import check, read


def compare(ledger):
    from probefork import Oracle, Table

    lines = csv.DictReader(StringIO(ledger.decode("ascii")), delimiter="\t")
    full = ordinary = 0
    for rec in read():
        for letter, last in (("A", 6), ("B", 7)):
            line = next(lines)
            check(line["arm"] == letter and int(line["draw"]) == rec.draw, "position")
            table = Table(34, (*rec.columns[:6], rec.columns[last]))
            oracle = Oracle(table)
            for j, value in enumerate(oracle.q(3)):
                expected = int(line[f"q{j}"]), int(line[f"stop{j}"])
                check((value.solved, -value.neg_cost) == expected,
                      "forced value", rec.draw, letter, j)
                full += 1
            # Forbid e as a purchase, but preserve the original singleton target.
            reduced = Table(34, rec.columns[:6])
            result = Oracle(reduced, target=table.blocks).value(3)
            check((result.solved, -result.neg_cost) ==
                  (int(line["no_e"]), int(line["no_e_stop"])), "forbidden value", rec.draw)
            ordinary += 1
    check(next(lines, None) is None, "unexpected extra record")
    return dict(forced=full, ordinary=ordinary)
