# Lean verification

The proofs establish the [certification hierarchy](../docs/hierarchy.md), the [minimum number of probes](../docs/minimum.md), the [simultaneous information gap](../docs/information.md), the [convex cost characterization](../docs/convex.md), the [sharp width criterion](../docs/width.md), the [general row lower bound](../tools/extrema/README.md#an-elementary-lower-bound-for-every-order), the [named-row thresholds and prices](#which-cases-are-solved) and the [one-error coverage bounds](Tolerance.md).

## Run the check

From the repository root, with Lean 4.36.0 available, run

```sh
sh formal/check.sh
```

The [toolchain pin](lean-toolchain) selects that release under Elan. A standalone Lean installation on `PATH` also works. The script needs a POSIX shell and `awk`. Only Lean's `Init` library is imported from outside this directory. The check requires neither Mathlib nor Python.

The script rebuilds the modules with two Lean threads and treats warnings as errors. [Check.lean](Check.lean), [Extended.lean](Extended.lean), [CheckWidth.lean](CheckWidth.lean), [CheckTolerance.lean](CheckTolerance.lean) and [RowsCheck.lean](RowsCheck.lean) import the results, apply them at explicit types, check examples, and print transitive axiom dependencies. The script accepts only Lean's standard `propext`, `Classical.choice` and `Quot.sound` in those reports. Finite computation uses kernel reduction. There are no admitted proofs or native evaluation axioms. Generated files and `axioms.txt` go to `work/formal/checked/`.

## What the numbers mean

Every row has weight one. A binary probe costs one purchase. A legal tree may stop early and may choose a different next probe for each outcome. A leaf certifies a row exactly when it contains a single row. All upgraded menus below separate every row. Divide counts by the number of rows for success probabilities.

| Seed | Arm | Forced first probe in order a, b, c, d, e | Adaptive | Fixed |
| --- | --- | --- | ---: | ---: |
| Switch, 16 rows | + | 4, 4, 4, 5, 3 | 5 | 3 |
| Switch, 16 rows | − | 3, 4, 4, 3, 3 | 4 | 3 |
| Spectrum, 10 rows | + | 6, 6, 5, 6, 7 | 7 | 6 |
| Spectrum, 10 rows | − | 6, 6, 5, 6, 6 | 6 | 6 |
| Information, 16 rows | A | 4, 3, 2, 3, 4 | 4 | 3 |
| Information, 16 rows | B | 3, 3, 2, 3, 3 | 3 | 3 |
| Regret, 14 rows | A | 5, 4, 4, 4, 3 | 5 | 3 |
| Regret, 14 rows | B | 3, 4, 4, 4, 5 | 5 | 3 |

Each entry uses three purchases. The argument `2` in `ForcedOptimum` is the remaining budget after the first purchase. All four pairs match on all 32 indexed cell-size multisets and every labeled law through order two.

[Seeds.lean](Seeds.lean) and [Evidence.lean](Evidence.lean) state the input masks explicitly. Bit `i` gives the answer on row `i`. The first four tests are common. Two alternative readings for `e` define the two arms. Compare [`COLUMNS`](../probefork/hierarchy.py), [`seed` and `EXTRA`](../probefork/realize.py), and the [decoded support masks](../tools/extrema/witnesses.txt). The Lean name `penalty` corresponds to the Python seed `regret`.

## Every order

For any natural number `d`, let `k = d + 2`. Each extension introduces a fresh bit and replaces the distinguished probe by its XOR with that bit. The row count and both columns of optimal values in the table scale by `2^d` at budget `k + 1`. The forced first-action vectors in the table apply to the seeds. In the extensions a new bit can be an optimal root in both arms.

The formal menu lists the distinguished probe first. The nested row pairs and this ordering are indexing conventions. Each extension includes both values of the new coordinate for every earlier row.

| Result | Main declarations |
| --- | --- |
| Upper bounds and attainment for adaptive, forced and fixed plans | [`bellman_exact`, `forced_exact`, `fixed_exact`](Decision.lean) |
| Exact optimal counts, matching through order `k`, matching profiles on every subset, and strict refinement | [`switch_hierarchy`, `spectrum_hierarchy`](Hierarchy.lean), [`information_hierarchy`, `penalty_hierarchy`](Evidence.lean) |
| Equal scores for every common legal tree of depth at most `k` | [`Matched.common_score`](Paths.lean) |
| At least `k + 3` probes for a value gap, including a prefix completion argument with two probes remaining | [`minimum_menu`, `complete_exact`, `same_completion`](Minimum.lean) |
| With exactly `k + 3` probes, a certification gap of at most `min(2^k, ⌊N/4⌋)` rows | [`three_left`, `gap_bound`](Gap.lean) |
| An even number of rows and at least `2^k + 6` for a change in any optimal or forced-root certification value, or a change in optimal convex cost | [`row_bound`, `convex_row_bound`](RowBound.lean), [`product_row_bound`, `square_row_bound`](RowCosts.lean) |

The row bound needs equal-sized, fully separated supports, matching labeled counts at order `k` and matching profiles at order `k + 1`. It allows multiple changed columns and arbitrary menu width. [Trade.lean](Trade.lean) uses equality of second moments and a second occurrence of a changed cell size. [Projection.lean](Projection.lean) connects this argument to arbitrary ordered histories. [Routes.lean](Routes.lean) preserves a tree's first choice and can improve its final split. Spectrum attains the ten-row lower bound at `k = 2`.

## Which information is available to a policy?

[Policy.lean](Policy.lean) models a common deterministic rule with memory of every past summary, action and bit. After `j` share purchases, the rule sees the remaining menu, every fixed subset's cell-size histogram and labeled laws through order `k − j` at its current history. It has no access to hypothetical branches. The first paid choice is the first ordinary probe or the last distinct share, whichever comes first. After that choice the two continuations may use full arm information.

[Restriction.lean](Restriction.lean) proves that the observations agree at each such share-only history. [Sharp.lean](Sharp.lean) and [Penalty.lean](Penalty.lean) prove the sharp bounds. All counts below are multiplied by `2^d`.

| Pair | Separate optima | Maximum combined score | Common tree scores | Mean regret |
| --- | --- | ---: | --- | ---: |
| Switch | 5 and 4 | 8 | (4,4) or (5,3) | 1/32 |
| Regret | 5 and 5 | 8 | (4,4) | 1/14 |
| Spectrum | 7 and 6 | 13 | (7,6) | 0 |

For Regret the common seed tree reads `b,a,c,c,c,a,e` in breadth-first order with the zero child first. The equal scores give the same worst-arm regret. The integer bounds cover finite uniform mixtures with repetitions. General randomization by conditioning on the random coins is outside Lean.

## Information and convex costs

On the Information pair, the exact posterior entropy objective is the product `∏ s^s` over leaf sizes, including `0^0 = 1`. Taking its base-two logarithm and dividing by the row count gives expected posterior entropy. The sum of squares divided by the row count gives expected posterior size.

| Minimized quantity | Adaptive A | Adaptive B and both fixed |
| --- | ---: | ---: |
| Entropy product | `65536^(2^d)` | `186624^(2^d)` |
| Sum of squares | `32 × 2^d` | `36 × 2^d` |

[Information.lean](Information.lean) proves these integer minima and the exact product ratio. Its logarithmic interpretation gives an information advantage of `log₂(27/16)/8` bits. The proof allows a different optimal plan for each criterion.

For the general theorem let `F(0) = 0` and assume nondecreasing first differences. Scalars can be any linearly ordered additive group with integer scaling. At width `k + 3`, [`convex_gap_iff`](CostBounds.lean) characterizes a gap by `F(1) + F(3) > 2F(2)`. [Balanced.lean](Balanced.lean) checks all 256 subsets of the three-bit cube and proves that only four survivors can prevent a balanced final split. Over arbitrary finite widths, [`affine_determines` and `convex_characterization`](Affine.lean) show that the matched data determine the optimum precisely for costs affine on the positive integers.

The construction uses `r = m + 2`, with `2^(k+1) × r` rows and `k + 3 + ⌈log₂(r−1)⌉` probes. [TaggedFamily.lean](TaggedFamily.lean) proves matching and refinement, [TaggedOptima.lean](TaggedOptima.lean) gives optimal costs, and [Quantities.lean](Quantities.lean) gives closed forms for entropy products, squared sizes and missed rows with one or `r` guesses. The proofs compare excess mass above each integer threshold. See [Leaves.lean](Leaves.lean), [Hinges.lean](Hinges.lean), [CostLift.lean](CostLift.lean) and [LogProduct.lean](LogProduct.lean).

## Sharp width

[Width.lean](Width.lean) proves the necessary direction of the [fixed-width theorem](../docs/width.md). Write `L = 2^(width−k−1)` when the budget fits in the menu. If all second differences from `2` through `L−2` vanish, the optimum agrees across the two arms. This needs only the labeled counts at order `k` and distinct complete responses. [WidthForced.lean](WidthForced.lean) gives the same result for every forced first action.

The key step is `Resolves.split_missing`. Two missing suffix words differ on some remaining coordinate. The proof finds such a coordinate recursively, using only capacities and survivor counts. On a cell with between two and `2L−2` rows, split two survivors when the cell has at most `L` rows, or split two missing words otherwise. Both children then have between one and `L−1` rows. At the extremes every split has the same unordered sizes.

[WidthCriterion.lean](WidthCriterion.lean) proves the converse and the minimum formula. If the first strictly positive second difference at an index of at least two occurs at `r`, the minimum width is **`k + 1 + ⌈log₂(r+2)⌉`**. [ListWidth.lean](ListWidth.lean) specializes the result to lists of guesses and squared sizes.

The proof of sufficiency uses the four explicit initial tables in [PackedData.lean](PackedData.lean), corresponding to initial cell sizes 2, 3, 4 and 5. They are the column masks of [`packed_seed`](../probefork/realize.py) at one tag bit. The size-five case takes the complement of size three within two tags. The construction repeats the marker bit to select the all-ones tag, then adds full 32-word tags. [PackedProfiles.lean](PackedProfiles.lean) proves the matching and refinement properties. [PackedExcess.lean](PackedExcess.lean) and [PackedOptima.lean](PackedOptima.lean) give the lower bounds and feasible plans. [CheckWidth.lean](CheckWidth.lean) tests the boundary cases from a separate module.

## One possible error

The [one-error verification guide](Tolerance.md) gives the theorem statements, witness masks and parameter conventions. At budget `q = k+1 ≥ 4`, the first possible width for an error-tolerant gap is `q+1`. For the greatest clean gap `G_q`, Lean proves `G_q ≤ (q−1)/(q+3)`, exact attenuation under a uniformly located error, the explicit majority-block family and two-sided reciprocal bounds. The leading constant four at powers of two is unconditional. The all-length leading constant takes [efficient cube coverings](CoverInput.lean) as an explicit hypothesis.

## Which cases are solved?

[RowsCheck.lean](RowsCheck.lean) imports the named-row results. Each of these tables has five ordinary columns followed by one replacement. Read masks from the least significant bit, with case numbers starting at zero. As elsewhere, the internal sublist convention puts the distinguished column first. Forced vectors below use printed column order 0 through 5.

| Rows | Forced counts in A | Forced counts in B | Adaptive A, B | Best fixed in both |
| ---: | --- | --- | --- | ---: |
| 18 | 4, 4, 4, 4, 4, 4 | 4, 4, 4, 4, 4, 3 | 4, 4 | 4 |
| 22 | 3, 3, 3, 3, 3, 4 | 3, 3, 3, 3, 3, 3 | 4, 3 | 3 |
| 26 | 3, 4, 2, 3, 2, 3 | 4, 3, 2, 3, 2, 3 | 4, 4 | 2 |

[RowsSeed.lean](RowsSeed.lean) gives the exact masks and checks all three examples. In addition to identical labeled counts through order two and identical profiles on all 64 batches, each fixed batch isolates the same named rows in the two arms. [RowsFlags.lean](RowsFlags.lean) proves the correspondence between the enumeration and case isolation. The [population minima](../tools/rowcheck/bounds.md) for the three phenomena use separate exhaustive code. The Lean examples establish attainability.

### A sharp threshold

`Named` in [Rows.lean](Rows.lean) compares the presence or absence of an isolating certificate for **each row on each fixed design**. It does not give the readings. Assume distinct complete responses, common ordinary tests and a single replaced column. A color records whether that bit changes. A doubleton is a pair of cases identical on all ordinary columns.

- [`named_iff_mixed`](RowsGeometry.lean) shows that every ordinary cell containing both colors must contain a doubleton of each color, and conversely. The same file proves the distance-three separation of oppositely colored ordinary singletons.
- [`named_threshold`](RowsBound.lean) proves at least `k+4` columns and `k+1` purchases are necessary for any difference in optimal count or prescribed-first count when labeled counts match through order `k`. Higher-order profile agreement is unnecessary for this direction. [RowsMass.lean](RowsMass.lean) gives a population lower bound of `2^k+5` for this setting at any budget.
- [`named_hierarchy`](RowsSeed.lean) attains the width and purchase bounds simultaneously for every `k = d+2`, with full profile agreement. [RowsLift.lean](RowsLift.lean) proves the named match persists through each extension. The 22-row values in the table scale by `2^d`.
- [`Opening.policy_limit`](RowsOpening.lean) proves a sharp combined count of `7 × 2^d` for the 26-row extension. Each separate optimum is `4 × 2^d`. The policy sees the entire named advice at the root and then the observations in [Policy.lean](Policy.lean) up to its first paid choice. The identities of conditional survivors are outside this observation model. The two common trees attain `(3,4)` and `(4,3)` times `2^d`, so equal randomization gives regret `1/52` in either arm. The 22-row extension admits a single tree optimal in both.

### What is special about two purchases?

Assume distinct complete responses and shared ordinary readings. There is just one changed column, called `e`. A profile discards the reading labels and keeps the multiset of cell sizes. The indexing of the tested batch is retained.

| Available information | Lean result |
| --- | --- |
| The identities of the cases isolated by each affordable fixed design, plus the profiles through triples | All forced values, the adaptive optimum and every inclusion price agree. No labeled-law match is needed. |
| Every named fixed success, plus the profiles through pairs | A gap in the adaptive optimum requires at least 16 cases and six tests. Both bounds are attained together. |
| Every named fixed success, with no profile or labeled-law assumptions | A gap in the optimum requires at least six cases and four tests. Two purchases suffice to attain both bounds. |

For the first row, [RowsOrientation.lean](RowsOrientation.lean) and [RowsCoherence.lean](RowsCoherence.lean) align the two answers of `e`. If a pair of tests isolates a case in an ordinary cell, all the cases in that cell change the same way. Triple profiles force a consistent orientation across all such cells that split unequally. [RowsTwo.lean](RowsTwo.lean) then checks the values and prices. Miss prices can still change, as the five-row example in [RowsSwap.lean](RowsSwap.lean) shows.

For the second row, [RowsPressure.lean](RowsPressure.lean) forces oppositely oriented cells. [RowsBalance.lean](RowsBalance.lean), [RowsObstruction.lean](RowsObstruction.lean) and [RowsSharp.lean](RowsSharp.lean) prove that each color requires at least eight cases. Two ordinary singletons in their complements agree on at least two ordinary coordinates and differ on at least three others.

[RowsException.lean](RowsException.lean) checks the sharp example. The five ordinary masks are `194, 49664, 62412, 3888, 65280` and the final alternatives are `43690` and `43605`. The fixed optimum is one in both arms. Adaptive counts are one and two. Of the 64 indexed profiles, only the one for tests `{0,1,5}` differs. It has sizes `1,1,2,2,4,6` versus `1,1,2,2,5,5`. The only labeled pair that differs is `{0,5}`. This is a table-level control outside the training generator's strict pairwise requirement.

For `k = d+1`, [RowsDefect.lean](RowsDefect.lean) moves the single exceptional profile to order `k+2` by replacing the final test with `d+1` parity shares. All profiles affordable at budget `k+1` then match, as do labeled counts through order `k` and the names isolated by every fixed batch. The best fixed rate is still `1/16`. Adaptive rates remain `1/16` and `2/16`. This is a different family from the one with complete profile agreement.

For the last row, [RowsRaw.lean](RowsRaw.lean) proves the lower bounds and the six-case witness. It also gives a seven-case example where the optima coincide but a target costs more to include on one side.


### Prices and optimal sets

Use the [case explorer](../docs/diagnosis.md) to inspect a row. [RowsPrice.lean](RowsPrice.lean) defines `Feasible` by existential quantification over legal trees. `Within` means that a solution satisfying the case-specific constraint loses at most a stated number of successes. In [RowsVerify.lean](RowsVerify.lean), `Price` requires every loss threshold to match the proposed value. `none` denotes infeasibility.

- [`shortest_path`](RowsRoute.lean) gives the exact equivalence between loss thresholds for whole trees and paths of informative tests. Each edge costs the parent value minus the value after forcing that test. Stop on a non-singleton to require a miss and pay its remaining value. [RowsPrune.lean](RowsPrune.lean) licenses removing all nonsplitting choices.
- [`miss_two`](RowsMiss.lean) bounds the cost of a miss by two for populations of at least two. [`constrained_lift`](RowsTransport.lean) proves that the threshold for either request increases by exactly one unconstrained seed optimum in a single extension. The proof uses Bellman induction. [RowsStages.lean](RowsStages.lean) preserves both prices for every auxiliary assignment and increases the least successful depth by exactly `d`.
- [RowsFamily.lean](RowsFamily.lean) proves a recursion for every achievable set, including trees that stop early. [RowsMasks.lean](RowsMasks.lean) verifies all 53 and 50 sets for the two 22-row arms, their counts, their 1 and 16 maximizing sets and every row price. A has four mandatory rows and five rows costing one to include. All nine are optional in B. The other thirteen are infeasible in both.
- [RowsChoices.lean](RowsChoices.lean) proves uniqueness of the optimal set in A at every lift. In B it constructs a distinct optimal set for every assignment of one of 16 options to each of the `2^d` auxiliary bit strings. This gives a lower bound of `16^(2^d)` sets. Choices that interleave shares with ordinary measurements might give still more.

### First changes in individual price

For distinct complete responses, assume labeled counts agree through the measurement budget. An inclusion-price increase requires at least **nine rows, five tests and three purchases** if every affordable fixed design isolating the first target also isolates the second. [`inclusion_threshold`](RowsNine.lean) allows different names in the two tables, any number of changed columns, and no information about the fixed successes of other targets. The crucial local bounds are proved in [RowsPeel.lean](RowsPeel.lean) and [RowsFive.lean](RowsFive.lean).

A miss-price increase requires at least **five rows, three tests and two purchases** with the fixed-certificate implication reversed. See [RowsFirst.lean](RowsFirst.lean). Both thresholds are attained with just one changed column, common names, full labeled-law equality and all named matches. For a single replacement and all named matches, [RowsNormalize.lean](RowsNormalize.lean) reduces the labeled-count requirement for the inclusion threshold to order two at every budget. [RowsFreeCounts.lean](RowsFreeCounts.lean) removes it entirely for the miss threshold. [RowsSwap.lean](RowsSwap.lean) checks the five-, nine- and eleven-row examples. The separate lower bound for the specific costly-to-optional transition is argued in [the swap analysis](../tools/rowcheck/swaps.md) outside Lean.

[RowsControls.lean](RowsControls.lean) checks the sharp examples and neighboring failures. It exhibits unequal labeled triple counts, a two-name exchange invisible to all affordable fixed designs but detected by a four-test batch, and the failure of general miss-price invariance when there is only one seed row.

## Scope

Lean checks mathematics from the stated masks and block entries. The proofs do not establish exhaustive search tallies or global extrema reported by the [enumeration](../tools/extrema/README.md). They also do not verify Python execution, physical realizations, the simulator's cost tie-breaker, the training experiments, real-valued logarithm identities or the optional transcript-only example in the minimum-probe note. Separate implementation checks include the [hierarchy checker](../tools/check_hierarchy.py), [convex checker](../tools/check_convex.py) and [witness replay](../tools/extrema/witnesses.py).

## Formal extensions

`make proof-all` runs the core build, the [negative controls](../tools/leancheck/README.md), the [replacement bound](../tools/namedbound/README.md), the [first unmatched deadline](../tools/firstdeadline/README.md), the [finite refinement](../tools/refinement/README.md), the [hidden-setting comparison](../tools/feedbackbound/README.md), the [local communication theorem](../tools/batchproof/README.md) and the [four-sign certificate](../tools/leafproof/README.md).

The hidden-setting check builds ten additional modules with fourteen dependencies. It proves the two disclosure inequalities for the four public views, including the case where the size of a resolved class is capped on just one arm. It also checks the distinct-word examples with parity extensions. The [recorded replay](../tools/feedbackbound/receipt.txt) covers 67 requested theorem roots. It audits the export and runs Lean's kernel and Lean4Lean. The noiseless count proofs leave channel costs, the guard constructions and limiting mixtures to the mathematical arguments and separate executable comparisons.

The [batch proofs](../tools/batchproof/README.md) check the per-batch bit thresholds, their connection to adaptive planning, and three distinct optimal counts when only two extra tests are available. The [export](../tools/batchproof/receipt.txt) starts at 80 theorem roots. Both kernels accepted all 2,757 declarations. The global communication bounds and the sharp ranges of scalar values use separate proofs and executable tests.
