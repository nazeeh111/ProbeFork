"""Weighted summaries from the independently replayed arm totals."""

import csv
from collections import Counter
from fractions import Fraction
from itertools import pairwise

from . import VIEWS, require
from .intervals import intervals


class Totals:
    def __init__(self, cohort, budget):
        self.cohort = cohort
        self.budget = budget
        self.pairs = self.mass = 0
        self.ledger = Counter()
        self.openings = Counter()
        self.rates = {v: Counter() for v in VIEWS}
        self.effects = {f"{b}-{a}": Counter() for a, b in pairwise(VIEWS)}
        self.per_pair = []

    def add(self, menu, checked):
        self.pairs += 1
        self.mass += menu.weight
        counts = []
        charges = []
        for view in VIEWS:
            arms, nodes = checked[view]
            wins, cost, unique = map(sum, zip(*arms))
            counts.append(wins)
            charges.append(cost)
            self.ledger.update(
                paths=2 * menu.n,
                purchases=cost,
                decisions=nodes,
                identified=unique,
                certified_ambiguity=wins - unique,
            )
            # Divide each system by its own two-arm size before weighting.
            w = Fraction(menu.weight, 2 * menu.n)
            self.rates[view].update(
                success=w * wins, unique=w * unique, ambiguity=w * (wins - unique), cost=w * cost
            )
        for j, effect in enumerate(self.effects.values()):
            diff = counts[j + 1] - counts[j]
            cheaper = charges[j] > charges[j + 1]
            effect.update(
                rate=Fraction(diff * menu.weight, 2 * menu.n),
                improved=menu.weight * int(diff > 0),
                cost_only=menu.weight * int(cheaper and diff == 0),
            )
        self.per_pair.append(counts)
        if menu.openings:
            # One common opening, then disclose the setting. Compare against
            # disclosure at the start (Known) and after two purchases (Counts).
            one = max(map(sum, zip(*menu.openings, strict=True)))
            first, second = counts[3] - one, one - counts[2]
            require(first > 0 and second >= 0, "disclosure timing", menu.name)
            self.openings.update(
                first=Fraction(first * menu.weight, 2 * menu.n),
                second=Fraction(second * menu.weight, 2 * menu.n),
                tight=menu.weight * int(second == 0),
            )

    def timing(self):
        if self.openings:
            return {
                "known_minus_after_one": str(self.openings["first"] / self.mass),
                "after_one_minus_counts": str(self.openings["second"] / self.mass),
                "equal_after_one_and_two_weight": self.openings["tight"],
                "weight": self.mass,
            }
        return None

    def result(self):
        require(
            self.pairs == self.cohort.count and self.mass == self.cohort.population,
            "population",
            self.cohort.key,
        )

        def fractions(totals):
            return {
                name: {k: str(Fraction(v, self.mass)) for k, v in fields.items()}
                for name, fields in totals.items()
            }

        record = {
            "cohort": self.cohort.key,
            "budget": self.budget,
            "records": self.pairs,
            "population": self.mass,
            "values": fractions(self.rates),
            "differences": fractions(self.effects),
        }
        if self.cohort.key == "optics" and self.budget == 3:
            record["pointwise_95"] = intervals(self.per_pair)
        return record


def check_display(file, rows):
    """Check every cell in the human-readable table against the exact totals."""
    with file.open(encoding="utf8") as f:
        table = csv.DictReader(f, delimiter="\t")
        labels = ["cohort", "budget", "records", "population"]
        labels += [prefix + view for prefix in ("pct_", "mean_tests_") for view in VIEWS]
        labels += [
            f"{prefix}_{b}_{a}" for a, b in pairwise(VIEWS) for prefix in ("points", "pct_improved")
        ]
        require(table.fieldnames == labels, "table headings")
        for item, row in zip(rows, table, strict=True):
            expected = {k: str(item[k]) for k in ("cohort", "budget", "records", "population")}
            for view in VIEWS:
                value = item["values"][view]
                expected["pct_" + view] = f"{float(100 * Fraction(value['success'])):.5f}"
                expected["mean_tests_" + view] = f"{float(Fraction(value['cost'])):.5f}"
            for a, b in pairwise(VIEWS):
                change = item["differences"][f"{b}-{a}"]
                expected[f"points_{b}_{a}"] = f"{float(100 * Fraction(change['rate'])):.5f}"
                expected[f"pct_improved_{b}_{a}"] = (
                    f"{float(100 * Fraction(change['improved'])):.5f}"
                )
            require(expected == row, "display", row.get("cohort"), row.get("budget"))
