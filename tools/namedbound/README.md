# Bounds with every fixed diagnosis preserved

This Lean extension verifies the upper bounds in [the half-gap section](../../paper/halfgap.tex). It uses the same legal trees, singleton verifier and Bellman optimum as [the main formalization](../../formal/Decision.lean).

## Run the proof check

From the repository root, with Lean 4.36.0 on `PATH` or available through Elan, run

```sh
sh tools/namedbound/check.sh
```

The checker selects the release in [formal/lean-toolchain](../../formal/lean-toolchain), prints its build directory under `work/named-bound/` and compiles the required project modules there from source. Each run starts with an empty directory. Only Lean's `Init` library is imported from outside the repository. The script uses a POSIX shell, `mktemp`, `awk`, `cmp` and `grep`. It runs independently of `formal/check.sh`.

[BoundChecks.lean](BoundChecks.lean) imports the proofs, applies them at explicit types and checks finite examples by kernel reduction. Warnings are errors. The script checks all 36 reported names and their dependencies, then compares the complete output to [axioms.txt](axioms.txt). The only allowed axioms are Lean's `propext`, `Classical.choice` and `Quot.sound`. The script also tests the audit on three altered reports and asks Lean to reject a false inequality.

## Statements

Use a common list of distinct row names and a common binary test menu. List each test once for the paper's single-use convention. A fixed batch isolates a name when that row is the unique survivor of its readings. [`Named`](../../formal/Rows.lean) means that **every fixed subset isolates the same names in both tables**. It does not require identical readings. With distinct complete words, certification in the paper is exactly singleton identification.

Let $a$ and $c$ be the optimal certified counts on A and B at a common hard budget, $N$ the number of rows, $d$ an upper bound on the number of changed columns and $m=2^d$. The table gives the integer inequalities verified in Lean. Normalized interpretations assume $N>0$.

| Declaration in `ProbeFork.NamedBound` | Conclusion | Hypotheses beyond the common rows and menu |
| --- | --- | --- |
| [`replacements`](BoundGap.lean) | $a\le mc$, $c\le ma$, $m\lvert a-c\rvert\le(m-1)N$ | Named match, at most $d$ changed columns |
| [`one_replacement`](BoundGap.lean) | $2\lvert a-c\rvert\le N$ | Named match, one distinguished column with all ordinary columns shared |
| [`prefix_comparison`](BoundHorizon.lean) | $4a\le3c+N$ at budget $k+1$ | Labeled counts agree through order $k$. B separates all its rows. The row types may differ. |
| [`short_replacements`](BoundHorizon.lean) | $(4m-3)\lvert a-c\rvert\le(m-1)N$ at budget $k+1$ | Named match, at most $d$ changes, separation on both sides and labeled counts through $k$ |
| [`short_one`](BoundHorizon.lean) | $5\lvert a-c\rvert\le N$ at budget $k+1$ | One replacement, named match, both menus separating and the paper's `Matched` condition |

The first two bounds hold at any budget. For one replacement at the first possible deadline, [the companion proof](../firstdeadline/README.md) sharpens the additive bound to strictly below $1/6$. The short-horizon argument needs only the labeled counts from [`Matched`](../../formal/Seeds.lean). Equality of the profile multisets for larger subsets is unnecessary for this upper bound. Lean writes the absolute difference of natural numbers as `max (a-c) (c-a)` because subtraction truncates at zero.

## Why replay works

For each row, record the answer differences between A and B. A correction is a proposed vector of these bits. [BoundReplay.lean](BoundReplay.lean) swaps the corresponding branches of an A tree, preserving feasibility. Each B measurement remains genuine. A row whose correction was guessed correctly sees the same tests as in A. The named match then transfers that row's singleton certificate. The tree also specifies legal actions on other branches, including histories that A would never reach.

[BoundMass.lean](BoundMass.lean) proves that an optimum exists for arbitrary common weights and connects unit weights to the original Bellman counts. For common nonnegative weights, [`weighted_gap`](BoundGap.lean) allows any list of $s$ corrections covering the rows. Each successful row contributes to at least one replay, so $a\le sc$ and $c\le sa$ for the optimal weights.

Write $W$ for total weight and $M$ for the greatest weight of rows sharing one correction. Lean proves that the maximum exists, $W\le sM$, $a+M\le c+W$ and $c+M\le a+W$. For $W>0$ and $s>0$ this gives

$$
\frac{\lvert a-c\rvert}{W} \le 1-\frac{M}{W} \le 1-\frac{1}{s}.
$$

[`weighted_replacements`](BoundGap.lean) specializes to $s=2^d$. The weight type is a linearly ordered commutative additive monoid with natural scaling. Adding the same term preserves and reflects the order, as specified by Lean's `NatModule` and `OrderedAdd` interfaces. No rationality assumption is needed. A zero-weight row still counts as a possible survivor.

At budget $k+1$, [BoundHorizon.lean](BoundHorizon.lean) compares the final purchase in equal-sized cells. For cells of size 0, 1, 2 or 3 a separating menu gives optimal final counts of 0, 1, 2 or 1, respectively. A larger cell yields at most one success. Adding the inequalities for both children of each prefix gives $4a\le 3c+N$. Combining this with $a\le mc$ and exchanging the tables gives the stated short-horizon bound.

## The factor of two is attainable at minimum width

[Minimum.thirty](BoundMinimum.lean) checks two 30-row tables with six columns. The last column changes. All 64 fixed subsets retain the same isolated names and profile, and labeled counts agree through pairs. The old menu has a collision. Both complete tables separate every row. With three purchases the adaptive scores are **2 and 1**, while the best fixed batch scores 1 in each table. Forcing the first test to be column 0 through 5 gives counts `1,1,1,2,1,2` and `1,1,1,1,1,1`.

[Minimum.seed_mask](BoundSeedNames.lean) uses the [complete list of possible outcomes](../../formal/RowsFamily.lean) to verify that every A tree scoring two identifies exactly the zero-based names **10 and 22**. [Minimum.exact_hits](BoundLabels.lean) proves the same for the copies of those names under all parity lifts. B can certify every copy of either chosen name together, by [Minimum.right_copies](BoundLabels.lean).

For $k=2+j$ let $t=2^j$. The [parity extension](../../formal/RowsLift.lean) gives two families retaining every match at budget $k+1$.

| Source | Rows | Tests | Adaptive A, B | Fixed A, B | Uniform gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Minimum.all_orders](BoundMinimum.lean) | $30t$ | $k+4$ | $2t,t$ | $t,t$ | $1/30$ |
| [Ratio.all_orders](BoundRatio.lean) | $40t$ | $k+5$ | $2t,t$ | $t,t$ | $1/40$ |

[Minimum.minimum_width](BoundMinimum.lean) applies the [named threshold](../../formal/RowsBound.lean). Any one-column pair with the stated named and labeled agreements and a value gap needs at least $k+4$ tests and $k+1$ purchases. The minimality claim concerns width and budget. The smallest population attaining the ratio is a separate question.

## A gap and opposite unique first purchases

[Opposite.thirty_eight](BoundOpposite.lean) checks a separate 38-row pair with seven columns at budget three. All 128 fixed subsets match on profiles and isolated names, all labeled counts agree through pairs, and the replacement resolves a collision in both arms. Both fixed optima are 1.

| Arm | Optimal counts when starting with test 0 through 6 | Adaptive optimum | Unique best first test |
| --- | --- | ---: | ---: |
| A | 2, 2, 2, 2, 3, 2, 2 | 3 | 4 |
| B | 2, 2, 2, 2, 3, 2, 4 | 4 | 6 |

The theorem verifies these masks, including the uniqueness of each best opening. Its scope is this finite witness. It imports only the project's fixed-diagnosis checks and their prerequisites.

## Why uniform weights matter at the short horizon

[reweight](BoundPrior.lean) works for any one-replacement pair attaining the factor of two. Fix an optimal A tree and give its successes weight $r+1$ for any nonnegative integer $r$, with weight 1 on every other row. Both arms use this same positive prior. A can only certify $2t$ rows and B can only certify $t$. Replay forces B to attain its upper bound of $(r+1)t$ in weight. [Minimum.named_weights](BoundMinimumPrior.lean) and [weight_plan](BoundScalar.lean) give the exact formula over the same ordered weight types used above. Give all copies of names 10 and 22 weight $w$ and every other row weight 1, with $w\ge 1$. The optimal weights are $2tw$ and $tw$ on total weight $(2w+28)t$. The normalized gap $w/(2w+28)$ approaches $1/2$ as $w$ grows. This calculation varies the prior on an existing pair. The uniform-population construction in the paper is separate.

- [Minimum.quarter](BoundMinimumPrior.lean) uses weight 14 on the $2t$ optimal A successes. The scores are $28t$ and $14t$ on total weight $56t$.
- [Ratio.quarter](BoundPrior.lean) uses weight 19 on the $2t$ optimal A successes. The scores are $38t$ and $19t$ on total weight $76t$.

Both normalized differences are **$1/4$**. The matching assumptions still compare unweighted counts, profiles and named sets. This example does not assert equality of weighted word probabilities.

## Finite controls and scope

- [`Controls.two_to_one`](BoundChecks.lean) has ten rows and five tests. With two purchases the scores are 2 and 1. The changed column has unequal labeled counts in this example.
- [`Controls.prior_control`](BoundChecks.lean) checks a rational prior with correction masses $3/4$ and $1/4$, and checks the stopping rule on a point mass.
- [`Controls.without_names`](BoundChecks.lean) has four rows and three tests. Both complete tables separate every row. One changed test removes a singleton, breaking the named condition. At one purchase the scores are 1 and 0. The checker confirms Lean rejects $1\le 2\cdot0$ on these tables.

The [finite-horizon section](../../paper/first-horizon.tex) gives the mathematical statements. These proofs concern deterministic adaptive trees. Division into probabilities and the usual conditioning argument for independent policy randomness are mathematical interpretations outside the Lean code. The [asymptotic lower-bound construction](../../paper/halfgap-proof.tex) is outside this check.
