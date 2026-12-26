# Replaying the placement experiment

[Protocol](../../experiments/placement/PROTOCOL.md) · [Raw observations and weights](../../results/placement/) · [Audit results](evidence.json) · [Independent physical checks](../placementcheck/README.md) · [Sign theorem](../leafproof/README.md) · [A circuit counterexample](WITNESS.md)

Can a trained policy change its first test when the distribution of all readings stays fixed? This checker reconstructs the active decisions from the two public prediction tables of each arrangement. It compares every maximizing set, selected action, terminal survivor set, purchase count, failure category, summary and crossed interval with the release. It uses NumPy and the Python standard library. It does not import the simulator, trainer, deployment program or paper tables.

## Independent results

On the 320 primary aperture pairs, the best shared first test with optimal continuation solves 6,693 of 20,480 worlds. Separate exact optimization solves 7,347. Each learned method contributes 24 seeds, with every pair and all 64 worlds kept together. The five primary estimates are percentage-point differences with 99% crossed percentile intervals.

| Contrast | Difference | Interval |
| --- | ---: | ---: |
| Plan minus common opening | +3.1795 | [3.0922, 3.2751] |
| Sample minus common opening | +3.0570 | [2.9228, 3.1809] |
| Together minus Plan | −0.0022 | [−0.0165, 0.0053] |
| Together minus Apart | −0.0004 | [−0.0045, 0.0033] |
| Together RL minus Apart RL | −0.0517 | [−0.1630, 0.0175] |

The first two gains survive every test priority order. All five contrasts have the same estimates and interval endpoints across orders. The other three intervals include zero. On this selected population the results support changing openings using the known response model. They do not establish an improvement from putting matched arrangements together during training.

The smooth hand rule matches the optimal count across all five transfer groups, 19,103 out of 53,248 worlds. Its primary expenditure is 2.998 purchases per trial, versus 2.806 for the minimum-cost optimum. An [executable synthetic circuit](WITNESS.md) breaks this count agreement. That note also derives a sufficient margin for smooth planning and checks it on the circuit.

The [receipt](evidence.json) covers 665,600 deployed trees and 21,299,200 world paths. Of 240 fitted heads eligible for the sign theorem, 195 pass for two settings. All 24 Plan and all 24 Sample fits pass, each with largest cap exactly two. None of 48 untrained scalar controls passes. The masked and network variants use different features and are outside the theorem.

All 170 deployment and reference arrays match the reconstruction. The 18,836 discrete fields of the five public tables agree exactly. The largest absolute difference among 40,176 rendered real values is $2.64\times10^{-16}$, from percentile interpolation. The checks reject all 39 deliberate changes.

## Reproduce

Run from the repository root with Python 3.11 or later and NumPy 2. Set the CPU libraries to one thread. For a fresh check run

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.placementreplay
~~~

To separate reconstruction from comparison, use a fresh file name. The first command only needs apparatuses, source fingerprints and fitting records. It saves predicted tables and the fingerprints of each expected trajectory array before reading any deployment results.

~~~sh
python -B -m tools.placementreplay --independent work/placement-audit.json
python -B -m tools.placementreplay --compare work/placement-audit.json
~~~

On the shipped files the logical fingerprint of the independent reconstruction before comparison was `3faed6ea2a37e29fbcd6fbabcc960e632de88aa0b26bb877dd4da47dda86402a`. This includes the original timing metadata. With `--print` the comparison emits a fresh receipt. The default verifies the bundled one. Stored file hashes guard against accidental changes. Rebuild from source for an independent check.

## What the programs check

1. [Inputs](inputs.py) requires all 288 checkpoint and training files before reading transfer instruments. It checks the two training pools, the published data plan, overlap of physical identifiers and response signatures, and the earlier 24 controllers used for comparison. It reconstructs initial weights from the CPU random stream. Every deployed measurement is re-evaluated using the prior [independent gate and field calculations](../poolingreplay/inputs.py).
2. [Grid](../unknownreplay/grid.py) intersects the observed responses. There are 379 cells per arrangement, including 99 potential decisions before purchase three. [Policies](policy.py) rebuilds scalar and neural action scores. [Checks](checks.py) requires identical maximizing sets at equal live sets and remaining budgets. It exchanges settings, permutes rows and columns and flips polarities on the first two instruments per cohort. An independent one-sided row permutation must leave the masked policies unchanged.
3. [Classical prices](rules.py) extend the [earlier independent optimizer](../unknownreplay/pricing.py). With at most 96 purchases across 32 worlds, ranking a tree by $128$ times the number solved minus expenditure gives the required count and cost order. This reconstructs the forced opening values and minimum costs for each instrument. It also prices a planner maximizing the accuracy of one guess, and searches all 21 fixed follow-up pairs after each first answer.
4. [Evidence](../unknownreplay/evidence.py) groups actual trials by terminal leaf. Each group determines the permissible public claims and the consequences of assuming either setting. [Analysis](analysis.py) combines both arrangements of one instrument and keeps every method aligned. It checks bootstrap draws against raw PCG64 words, sums crossed resamples in integer units and interpolates endpoint order statistics as fractions. The [comparison](compare.py) requires exact agreement on discrete fields and allows absolute differences up to $5\times10^{-14}$ on rendered real quantities. It changes every array from the primary cohort in memory and one entry in each result table. All 39 corruptions must fail.
5. [Sign verification](inputs.py) converts the represented coefficients to rationals and searches the cap by doubling and bisection. It independently checks all 152 possible $(s,r)$ values for 16 names and two settings. The [mathematical guarantee](../leafproof/README.md) concerns a binary predicate. The deployed policy scores below use the smooth utility.

## Numerical checks on the scalar planner

[Integer enclosures](enclose.py) apply to the scalar heads, including both initializations, the masked variant and the hand control. They are separate from the sign test. They condition on the exact represented weights. For a cell with $s>0$ worlds use $q=16r$, or $q=n_0 n_1$ for the masked input. Put

$$
 z = \frac{8(a+cs)+bq}{s}.
$$

The contribution is $3s\tanh(z/2)$. When $|z|<64$, the checker encloses $\exp(|z|/128)$ by rounding each term of its power series downward and upward on a grid of spacing $2^{-120}$. The terms after degree 24 sum to at most $2/(2^{25}\,25!)$ since the argument is at most one half. Squaring the interval seven times encloses $\exp(|z|)$. Apply $(x-1)/(x+1)$ monotonically and restore the sign. At $|z|\ge64$, use $\exp(|z|)>2^{64}$ directly.

All leaf intervals must fit within a single tick of $10^{-16}$. A sum adds the child widths, and maximizing keeps the largest width bound. Thus a three-purchase action score has width at most eight ticks. Scores on legal children add disjoint mass, bounded by $3\cdot32$ in absolute value. The [checker](enclose.py) uses arbitrary precision integers for the exponentials and signed 64-bit integers for the final sums. Even the sum of two dummy entries of mass 32 fits. It requires the whole interval for **every legal scalar score** to lie inside the corresponding six-decimal bin. The smallest remaining distance to a bin boundary, in ticks, is `margin_ticks`. The 240- and 720-parameter neural controls use independent floating-point reconstruction.

On these inputs, 173,522,192 legal scalar action scores are enclosed inside their six-decimal bins. The smallest certified margin is 5,054 ticks. The stored maximizing sets allow comparison to deployment. The raw floating-point scores are computed by this checker and are absent from the deployment archives.

Two sensitivity checks are exploratory. In `unrounded` each row contains the reported successes, lower and upper counts under real-valued maximization, number of arrangement and seed instances with distinct bounds, and number of reported openings strictly excluded by the real score intervals. The optimizer admits every action whose upper bound reaches the best lower bound. Its extrema are outer bounds because the intervals can overlap. The `precision` rows separately compare a nine-decimal deployment against the protocol's six decimals, holding priorities fixed. Fields are named in `precision_fields`. Gains and losses count changes in verified public identities. The final two fields count instances sensitive to independent choices among six-decimal ties and their total success range.

The one-step variant illustrates the effect of rounding. Keeping the recorded order and using nine decimals changes 2,224 of 15,360 primary openings across arrangements and seeds. The resulting trees gain 3,226 identifications and lose 4,838. No primary contrast uses this variant.

## Does the choice of priority matter?

[The order check](orders.py) varies one priority permutation per aperture system, holding it common across both arrangements, the 24 seeds and all policies. For the five primary contrasts it evaluates all 5,040 orders whenever independent resolution of ties could affect a contributing score. The shared-opening ceiling itself is constant. Each row under `order_sensitivity.contrasts` gives the observed difference in identity counts, smallest possible difference, sum over orders, largest possible difference, and number of systems where the aggregate difference changes with order. Divide the count differences by `trials` and the sum by $5040$ times `trials`. The extrema are attainable by choosing each system's order independently.

For each bootstrap draw the checker also prices the worst and best priority assignment with that draw's seed and system multiplicities. Taking quantiles of the two envelopes gives `endpoint_bounds`, one pair of bounds for the lower endpoint and another for the upper. These are conservative bounds for any single priority assignment because the maximizing orders can vary across draws. The main intervals remain conditioned on the recorded priority draw.

`optimal_suffix_purchases` counts total purchases, including the first test, if every method keeps its chosen opening and continues optimally for public identities. Divide by 64 times the cohort size and by the number of seeds for learned methods. `largest_settings` lists the sign certificates in seed order. The comparison verifies the stored training charges and timing metadata, without treating elapsed time as independently measured. These are within-project checks of simulations and deployed policies. Training replication is a separate exercise.
