# What matched, and what was optimized?

Run from the source root with the Python standard library.

~~~sh
python -BS -m tools.studychecks.strata
python -BS -m tools.studychecks.components
~~~

These checks revisit the main physical data after the original analysis. Neither calls the package's optimization code.

## Reconstruct the matching conditions

[The first checker](strata.py) tests the labeled pair counts within each stratum of final class size. It then partitions rows on every fixed subset containing the changed action until it finds the first mismatch for each of three quantities. These are the multiset of cell sizes, the total number of certifiable rows, and their identities. A batch certifies any cell equal to a complete signature block. Batches omitting the changed test agree by construction.

| Cohort | Pairs checked | All full words distinct | First differing profile at three | At four | All profiles agree |
|---|---:|---:|---:|---:|---:|
| Training circuits | 1,536 | 407 | 1,530 | 6 | 0 |
| Primary optics | 320 | 5 | 316 | 4 | 0 |
| Circuit stress | 128 | 35 | 128 | 0 | 0 |
| Optical stress | 80 | 12 | 80 | 0 | 0 |

Every pair passed the labeled checks. Of the optical transfer pairs, 308 already differed in certificate count on a fixed triple. The [complete counts](../../results/audit/matching.json) show why the [finite census](../../docs/census.md) is a distinct test. Its selection rule enforces all indexed profiles as well as disjoint optimal openings.

## Reconsider an optimal tree's component scores

[The second checker](components.py) starts from the public predictions in 320 optical systems, two arms and two budgets. A separate recursion considers all informative tests, allowing the agent to stop in an unresolved cell. It keeps the range of possible singleton counts at a maximal certificate count, again at minimal cost among those optima, and once more after putting singleton identification first.

| Objective | All certified | Singleton identifications |
|---|---:|---:|
| Maximize certificates | 15,557 | 8,008–8,368 |
| Then minimize total cost to 67,056 purchases | 15,557 | 8,026–8,250 |
| Archived choice among these optima | 15,557 | 8,120 |
| Maximize singletons, then total certificates | 14,179 | 9,461 |

The denominator is 20,480 equally weighted cases, counting each optical task once per hidden row. Among the 1,280 menu and budget combinations, 165 allow different singleton counts at the optimum and 101 still do after cost minimization. In 642 combinations the two objectives have no common maximizer. The [exact totals](../../results/audit/components.json) agree with the archived certificate counts and costs. Changing how ties are settled can reverse a comparison of unique identifications.

## Check dependence on individual seeds in joint evaluation

~~~sh
python -BS -m tools.studychecks.credits
~~~

The [sensitivity analysis](credits.py) reconstructs integer counts from all 96 two-budget seed summaries for the four treatments and two cohorts in the [joint-payoff experiment](../../docs/correspondence.md). It verifies both joint rates and their decomposition into the rate under random correspondence plus the covariance across hidden cases. The latter is computed inside each panel at its assigned budget before averaging. Multiplying two pooled marginal scores would include variation between systems and budgets.

The [record](../../results/audit/credits.json) contains the complete leave-one-seed-out sequence, the all-seed median and every component of the mean. The aperture comparison against shuffling changes sign if seed 211 is omitted. All reported primary means and intervals include it. This is an exploratory sensitivity diagnostic.

## Verify the joint successes directly from acquired readings

~~~sh
python -BI tools/studychecks/joint_paths.py > work/joint-paths.json
~~~

[The path verifier](joint_paths.py) projects each known response word on the tests bought on each arm. With only the released data and NumPy, it rebuilds the certificates and cross-arm successes from 1,515,520 aperture episodes and 606,208 signed-mask episodes. It also reconstructs the three contrasts using integer sums and the specified bootstrap draws. The [stored comparison](../../results/audit/joint-paths.json) records zero discrepancy in both cohorts. This check is conditional on the measurement choices. The [paired replay](../pairaudit/README.md) separately checks the learned decisions.

## Why the number of cases differs from the number of leaves

Run `python -B -m tools.studychecks.trials` with NumPy 2 to regenerate the [unit counts](../../results/audit/trial-counts.json). The 320 primary optical systems share an apparatus specification and have different candidate libraries. A successful ambiguity leaf with $c$ survivors corresponds to $c$ evaluations under a uniform prior. The 34,152 ambiguity leaves therefore account for 74,177 successful trials. Each distinct fitted seed, system, arm and budget scores its own leaves. Counting a successful leaf only once per tree would change the estimand.
