"""Rebuild address families and check the exact arrangement diagnosis frontier."""

import argparse
import csv
import json
import sys
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .solver import adaptive, batches

HERE = Path(__file__).resolve().parent
FIELDS = ("order", "names", "budget", "adaptive_certificate", "guess_at_certificate",
          "adaptive_guess", "fixed_certificate", "fixed_guess", "fixed_tv",
          "frozen_certificate", "frozen_guess")


def require(ok, *detail):
    if not ok:
        raise ValueError(*detail)


def digest(rows):
    return sha256(json.dumps(rows).encode()).hexdigest()


def specimens(k):
    """Construct the address pairs from the mathematical definition."""
    words = range(1 << k)
    odd = [u for u in words if u.bit_count() % 2]
    for u in words:
        aligned = u not in odd
        for x in (0, 1):
            yield u | (u << k), x, x if aligned else 1-x, 1-x if aligned else x
    for u in odd:
        edges = [v for v in words if (u ^ v).bit_count() == 1]
        for v in sorted(edges, key=lambda p: p ^ u):
            pair = (0, 1)
            if u in (1, 2) and v in (0, 3):
                pair = (int((u, v) in ((1, 3), (2, 0))),)*2
            for x in pair:
                yield u | (v << k), x, 1-x, 1-x
    for u in odd:
        yield u | ((u ^ 1) << k) | (1 << (2*k)), 0, 0, 0


def predictions(k, rows):
    """Reconstruct ordinary bits, X, Y, Z and the unchanged control column."""
    width = 2*k + 1
    n = (2*k+5) << (k-1)
    require(len(rows) == n, "specimen count", k)
    require(Counter((word, y) for word, x, y, z in rows)
            == Counter((word, z) for word, x, y, z in rows), "different frozen law", k)
    full = [[(word >> j) & 1 for j in range(width)] + [x, y, z, int(i < (k+2) << (k-1))]
            for i, (word, x, y, z) in enumerate(rows)]
    columns = [sum(row[j] << i for i, row in enumerate(full)) for j in range(width+4)]
    archive = HERE.parent / "depthcheck"
    prior = json.loads((archive/"values.json").read_bytes())
    reference, = (r for r in prior if r["order"] == k)
    require(reference["observations"] == digest(columns), "changed depth library", k)
    if k <= 3:
        measured = json.loads((archive/"devices.json").read_bytes())
        require({r["device"]: r["sha256"] for r in measured if r["order"] == k}
                == dict.fromkeys(("circuit", "grating"), digest(full)), "device mismatch", k)
    return full


def claims(k, b):
    """Analytic targets. Neither exact optimizer sees these values."""
    def changed(t):
        return Fraction((1 << t)-2, 1 << t) if t > 1 else Fraction(0)

    d = 2*k+5
    one = changed(b-k)/d
    two = changed(b-2*k)/d
    certificate = one + changed(b-(3*k+1)//2)/d
    guess = Fraction(1, 2) + 2*one
    frontier = [(one, 4*one)]
    if 2*two > one:
        frontier.insert(0, (2*two, 4*two))
    return certificate, guess, frontier


def audit(k):
    rows = list(specimens(k))
    predictions(k, rows)
    width, horizon = 2*k+1, 2*k+4
    half = Fraction(1, 2)
    locked = adaptive(rows, width, horizon, frozen=True)
    static = batches(rows, width, horizon, frozen=True)
    trees = adaptive(rows, width, horizon)
    fixed = batches(rows, width, horizon)
    for b in range(horizon+1):
        require(locked[b] == (0, half, half) and static[b] == [(0, half)], "frozen", k, b)
        a, g, u = trees[b]
        frontier = [(p, 2*s-1) for p, s in fixed[b]]
        require(g == u and (a, u, frontier) == claims(k, b), "price", k, b, trees[b], fixed[b])
        for p, s in fixed[b]:
            yield tuple(map(str, (k, len(rows), b, a, g, u, p, s, 2*s-1, *static[b][0])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="print the reconstructed prices")
    parser.add_argument("--orders", type=int, choices=range(2, 6), nargs="+", default=range(2, 6))
    options = parser.parse_args()
    orders = sorted(set(options.orders))
    records = [row for k in orders for row in audit(k)]
    if options.print:
        csv.writer(sys.stdout, lineterminator="\n").writerows([FIELDS, *records])
    else:
        with (HERE/"values.csv").open(encoding="utf8", newline="") as f:
            saved = csv.reader(f)
            require(tuple(next(saved)) == FIELDS, "unexpected columns")
            selected = [tuple(row) for row in saved if int(row[0]) in orders]
        require(records == selected, "values changed")
        print("Checked", len({r[:3] for r in records}), "budgets and", len(records),
              "fixed frontier points, with frozen controls")
