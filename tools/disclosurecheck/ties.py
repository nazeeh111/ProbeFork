"""Post hoc sensitivity to ties among success- and cost-optimal policies.

Report both attainable extrema for identifications on the full original
aperture cohort. The endpoints describe attainable policy outcomes. They
carry no sampling interpretation.
"""

import argparse
import gzip
import json
from collections import Counter
from functools import cache
from pathlib import Path

from . import PLAN, ROOT, VIEWS, require
from .menus import design, digest, read
from .replay import trace


def combine(left, right, price=0):
    """Children optimize independently after their public histories diverge."""
    return (left[0] + right[0], left[1] + right[1] - price, left[2] + right[2], left[3] + right[3])


def prefer(x, y):
    """Collect both attainable endpoints on an exact primary/secondary tie."""
    if x[:2] == y[:2]:
        return x[0], x[1], min(x[2], y[2]), max(x[3], y[3])
    return x if x[:2] > y[:2] else y


def extrema(arms, budgets):
    """Return (certifications, negative cost, fewest IDs, most IDs)."""

    @cache
    def partition(rows, j):
        return tuple(tuple(w for w in rows if w[j] == bit) for bit in "01")

    @cache
    def solve(a, b, free, h):
        wins = sum(len(rows) for rows in (a, b) if len(set(rows)) == 1)
        ids = int(len(a) == 1) + int(len(b) == 1)
        stop = wins, 0, ids, ids
        price = len(a) + len(b)
        if not h or wins == price:
            return (stop,) * 4
        best = [stop] * (3 if a and b else 1)
        masks_agree = forecasts_agree = True
        for j in free:
            x, y = partition(a, j)
            u, v = partition(b, j)
            if bool(x and y) != bool(u and v):
                masks_agree = False
            if len(x) != len(u) or len(y) != len(v):
                forecasts_agree = False
            if (x or u) and (y or v):
                later = tuple(i for i in free if i != j)
                zero = solve(x, u, later, h - 1)
                one = solve(y, v, later, h - 1)
                for k, current in enumerate(best):
                    best[k] = prefer(current, combine(zero[k], one[k], price))
        if not (a and b):
            return (best[0],) * 4
        known = combine(solve(a, (), free, h)[0], solve((), b, free, h)[0])
        return (
            best[0],
            best[1] if masks_agree else known,
            best[2] if forecasts_agree else known,
            known,
        )

    indices = tuple(range(len(arms[0][0])))
    result = {h: dict(zip(VIEWS, solve(*arms, indices, h), strict=True)) for h in budgets}
    solve.cache_clear()
    partition.cache_clear()
    return result


def example():
    # At budget one, test 0 certifies a repeated word on the left only.
    # Test 1 certifies a singleton on each side. Test 2 certifies just one.
    a = ("000", "000", "100", "110")
    b = ("000", "001", "100", "110")
    result = extrema((a, b), (1,))[1]
    require(result["raw"] == (2, -8, 0, 2), "tied example")
    require(all(result[v] == (3, -8, 1, 1) for v in VIEWS[1:]), "disclosed example")


def study(folder):
    example()
    cohort = next(c for c in design() if c.key == "optics")
    path = folder / "paths/optics.jsonl.gz"
    totals = {str(h): {v: Counter() for v in VIEWS} for h in cohort.budgets}
    count = 0
    with gzip.open(path, "rt", encoding="utf8") as f:
        header = json.loads(next(f))
        require(
            header == {"cohort": cohort.key, "source": digest(cohort.path), "protocol": PLAN},
            "source header",
        )
        for menu in read(cohort):
            menu.validate()
            counts = extrema(menu.arms, cohort.budgets)
            for h in cohort.budgets:
                row = json.loads(next(f))
                require(row["menu"] == menu.name and row["budget"] == h, "catalog order")
                for view in VIEWS:
                    total, neg_cost, lower, upper = counts[h][view]
                    score = row["scores"][view]
                    sides, _ = trace(menu, h, view, score["paths"])
                    won, cost, unique = map(sum, zip(*sides))
                    require(
                        (won, cost, unique) == (score["won"], score["tests"], score["unique"]),
                        "archive totals",
                    )
                    require(
                        (won, cost) == (total, -neg_cost) and lower <= unique <= upper,
                        "outcome outside extrema",
                        menu.name,
                        h,
                        view,
                    )
                    totals[str(h)][view].update(
                        certified=won,
                        cost=cost,
                        lower=lower,
                        upper=upper,
                        archived=unique,
                        variable_systems=int(lower < upper),
                    )
            count += 1
        require(next(f, None) is None and count == cohort.count, "aperture count")
    return {
        "archive": digest(path),
        "systems": count,
        "per_cell": count * 2 * cohort.spec["n"],
        "by_budget": totals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results/disclosure")
    parser.add_argument("--print", action="store_true", help="emit fresh JSON")
    args = parser.parse_args()
    values = study(args.folder)
    output = json.dumps(values, sort_keys=True, indent=2) + "\n"
    if args.print:
        print(output, end="")
    else:
        require(output.encode() == Path(__file__).with_suffix(".json").read_bytes(), "sensitivity")
        print("Verified identification extrema for", values["systems"], "optical systems")


if __name__ == "__main__":
    main()
