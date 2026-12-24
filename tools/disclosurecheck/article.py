"""Check the manuscript table, stress selection and net gains on apertures."""

import gzip
import json
from fractions import Fraction
from functools import cache
from itertools import pairwise

from . import ROOT, VIEWS, require
from .menus import design, read

RESULTS = ROOT / "results/disclosure"


def table():
    report = json.loads((RESULTS / "summary.json").read_bytes())
    data = {(p["cohort"], p["budget"]): p for p in report["populations"]}
    lines = (ROOT / "paper/generated/disclosure.tex").read_text(encoding="utf8").splitlines()
    cells = 0
    rows = (line for line in lines if "&" in line)
    for c, line in zip(design(), rows, strict=True):
        fields = [s.strip() for s in line.strip().rstrip("\\").split("&")]
        require(
            len(fields) == 10 and int(fields[1].replace(",", "")) == c.population,
            "paper population",
            c.key,
        )
        for h, rendered in ((3, fields[2:6]), (4, fields[6:])):
            if h not in c.budgets:
                require(rendered == ["--"] * 4, "unplanned budget", c.key)
                continue
            cert = [Fraction(data[c.key, h]["values"][v]["success"]) for v in VIEWS]
            exact = [cert[0], *(y - x for x, y in pairwise(cert))]
            for value, text in zip(exact, rendered, strict=True):
                require(
                    abs(100 * value - Fraction(text)) <= Fraction(1, 2000),
                    "display rounding",
                    c.key,
                    h,
                    value,
                    text,
                )
                cells += 1
    return cells


def first_tests(rows, budget):
    """A literal single-instrument search for all optimal first tests."""

    @cache
    def solve(live, h):
        if len(set(live)) < 2:
            return len(live)
        if h == 0:
            return 0
        # A measured test is constant. In a known setting only a
        # genuine split can improve on stopping.
        free = [j for j, bits in enumerate(zip(*live)) if len(set(bits)) == 2]
        return max(fixed(live, h, j) for j in free)

    def fixed(live, h, j):
        return sum(solve(tuple(w for w in live if w[j] == bit), h - 1) for bit in "01")

    values = [fixed(rows, budget, j) for j in range(len(rows[0]))]
    solve.cache_clear()
    return {j for j, value in enumerate(values) if value == max(values)}


def stress():
    counts = {}
    for c in design():
        if c.spec and c.spec["kind"] == "stress":
            counts[c.key] = 0
            for menu in read(c):
                a, b = (first_tests(rows, c.spec["budget"]) for rows in menu.arms)
                require(a.isdisjoint(b), "shared optimal opening", menu.name)
                counts[c.key] += 1
            require(c.count == counts[c.key], "stress population")
    return counts


def transitions():
    """Compare archived outcomes for each identical setting and name."""
    changes = [*pairwise(VIEWS), ("raw", "known")]
    output = {f"{b}-{a}": {"gained": 0, "lost": 0} for a, b in changes}
    count = 0
    with gzip.open(RESULTS / "paths/optics.jsonl.gz", "rt", encoding="utf8") as data:
        next(data)
        for line in data:
            row = json.loads(line)
            if row["budget"] != 3:
                continue
            paths = {
                k: [step[2] for arm in item["paths"] for step in arm]
                for k, item in row["scores"].items()
            }
            for a, b in changes:
                gains = output[f"{b}-{a}"]
                for x, y in zip(paths[a], paths[b], strict=True):
                    gains["gained"] += int(y > x)
                    gains["lost"] += int(y < x)
            count += 1
    require(count == 320, "primary population")
    return output


if __name__ == "__main__":
    print("Verified table cells", table())
    print("Disjoint optimal starts", stress())
    print("Gains and losses on the archived trees", transitions())
