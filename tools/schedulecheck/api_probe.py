"""Exercise ProbeFork on the finite two-device policy and repeated-tree laws.

The harness supplies hidden rows. Planning uses only the public menu, observed
responses and the remaining budget. The independent calculations in reference
provide expected values for the package to reproduce.
"""

from fractions import Fraction
from functools import cache
from itertools import product

from probefork import Completion, PooledEpisode, PooledOracle, Table

from .reference import check, pair, quadratic_cdf


class MaskPanel:
    """A public Table and a row-by-row reader for the displayed masks."""

    def __init__(self, rows):
        self.rows = rows
        columns = tuple(
            sum(int(v) << i for i, v in enumerate(col)) for col in zip(*rows, strict=True)
        )
        self.table = Table(len(rows), columns)

    def read(self, row, test):
        return int(self.rows[row][test])

    def compile(self):
        return self.table


def two_device_policy(game):
    """Replay the 368-pair witness in B, with nine purchases and exact reports."""
    panel = MaskPanel(game.rows)
    first_strategy = Completion(panel.table, variance="high")
    # Precompute local continuation values for the seven remaining purchases.
    future = game.step(game.closure(game.root, False), [1] * 8)
    counts = [0] * 4
    for truth in product(range(game.n), repeat=2):
        ep = PooledEpisode(panel, truth, 9)
        ep.measure(0, 5)
        obs = ep.measure(1, 5)
        bits = tuple(local[0][1] for local in obs.histories)
        # Prefer an answer-one device. Either ordering works when the answers tie.
        first = 1 if bits[1] else 0
        last = 1 - first
        while (j := first_strategy.choose(obs.live[first])) is not None:
            obs = ep.measure(first, j)

        # The final device can use any informative test. Maximize its chance
        # of completion at the realized deadline, even at a higher mean cost.
        while obs.remaining:
            mask = obs.live[last]
            cell = frozenset(i for i in game.all if mask & (1 << i))
            if len(cell) == 1:
                break
            value = {}
            for j, kids in game.tests[cell].items():
                value[j] = sum(future[k][obs.remaining - 1] for k in game.pair(kids))
            if not max(value.values()):
                break
            obs = ep.measure(last, max(value, key=value.get))

        reports = obs.reports()
        result = ep.submit(reports)
        check(result.valid and result.spent == 9 - obs.remaining, "invalid policy report")
        check(
            all(row in report.candidates for row, report in zip(truth, reports, strict=True)),
            "true hypothesis absent from report",
        )
        check(result.reward == int(all(len(r.candidates) == 1 for r in reports)), "reward")
        counts[2 * bits[0] + bits[1]] += result.reward
    check(counts == [91, 97, 97, 83], "two-device policy")
    print(f"PooledEpisode  |  counts for 00, 01, 10, 11 are {counts}  |  {sum(counts)} of 576")


def check_small_cdfs(law):
    """Compare every cut of small direct convolutions to the public method."""
    direct = [1]
    for n in range(1, 13):
        curr = [0] * (len(direct) + len(law.counts) - 1)
        for j, c in enumerate(law.counts):
            for i, paths in enumerate(direct):
                curr[i + j] += paths * c
        direct = curr
        cumulative = 0
        for budget, count in enumerate(direct):
            cumulative += count
            exact = Fraction(cumulative, 24**n)
            check(law.through(n, budget) == exact, ("completion CDF", n, budget))
            if law.counts[3] == 0 and 4 * n <= budget < 5 * n:
                via_binomial = quadratic_cdf(*law.counts[4:], n, budget - 4 * n)
                check(via_binomial == exact, ("binomial CDF", n, budget))


def check_moments(arm, game):
    panel = MaskPanel(game.rows)
    optimal = Fraction(game.pooled(2)[9], 576)
    for z in (Fraction(1, 3), Fraction(1, 2), Fraction(19, 20), Fraction(24, 25), Fraction(21, 20)):
        tree = Completion(panel.table, z)
        check(tree.law.moment(z) == game.moment(z), "discounted optimum")
        low, high = tree.bounds(2, 9)
        check(low <= optimal <= high, "discounted bounds")

    low = Completion(panel.table, variance="low").law
    high = Completion(panel.table, variance="high").law
    efficient = game.laws(True)[game.root]
    check({low.counts, high.counts} == set(efficient), "efficient completion laws")
    check(low.variance <= high.variance, "variance order")
    for law in {low, high}:
        check(law.mean == Fraction(game.cost[game.root], game.n), "minimum mean")
        check_small_cdfs(law)

    # Both high-variance laws here have support on depths 4, 5 and 6.
    p = high.through(9600, 45400)
    check(p == quadratic_cdf(*high.counts[4:], 9600, 7000), "large repeated-tree CDF")
    print(f"{arm}  |  n=9600 repeated-tree success {float(p):.12f}  |  exact fractions agree")


def tuple_curve(signatures):
    """Use full product rows, retaining all names of each signature class."""

    @cache
    def direct(group, budget):
        if len({signatures[i] for i in group}) == 1:
            return len(group)
        if budget == 0:
            return 0
        best = 0
        for j in range(len(signatures[0])):
            yes = frozenset(i for i in group if signatures[i][j] == "1")
            if yes and yes != group:
                best = max(best, direct(yes, budget - 1) + direct(group - yes, budget - 1))
        return best

    full = frozenset(range(len(signatures)))
    scores = [direct(full, b) for b in range(len(signatures[0]) + 1)]
    direct.cache_clear()
    return scores


def tied_signatures():
    # Rows 2 and 3 have identical signatures. Both must earn certification.
    rows = ["110", "100", "010", "010", "001"]
    panel = MaskPanel(rows)
    solver = PooledOracle(panel.table)
    for n in (1, 2, 3):
        tuples = list(product(range(len(rows)), repeat=n))
        signatures = ["".join(rows[i] for i in t) for t in tuples]
        for budget, wins in enumerate(tuple_curve(signatures)):
            expected = Fraction(wins, len(tuples))
            check(solver.value(n, budget) == expected, (n, budget, "ties and interleaving"))
            if n <= 2:
                score = 0
                for truth in tuples:
                    ep = PooledEpisode(panel, truth, budget)
                    obs = ep.observe()
                    while (action := solver.choose(obs)) is not None:
                        obs = ep.measure(*action)
                    result = ep.submit(obs.reports())
                    check(result.valid, "invalid tied report")
                    score += result.reward
                check(score == wins, "policy execution with ties")
    print("PooledOracle matched explicit product rows with tied signatures for n=1,2,3.")


def main():
    (a, b), _ = pair("pooled", 0)
    two_device_policy(b)
    check_moments("A", a)
    check_moments("B", b)
    tied_signatures()
    print("Pooled API checks passed.")


if __name__ == "__main__":
    main()
