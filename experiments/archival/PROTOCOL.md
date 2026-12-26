# Can a circuit-trained acquisition score transfer to archived comparators?

This is a contextual follow-up. The [archive study](../RECORDINGS.md) already used these same instruments with their setting given to other controllers. The [circuit fits](../placement/PROTOCOL.md) are finished. This plan follows them and precedes computing any new scores here. Only the two paired archive files, recorded data, matched training weights and initialization routine enter the new evaluation. No fine-tuning, new fits, model selection or comparison to new placement test outcomes. This is a local analysis plan without third-party registration.

## Records and scope

Use every entry in the paired airfoil and IRAS files, in that order, retaining original file order, group, design and row identifiers. There is no additional sampling or outcome screen. Each group comprises 16 recorded cases drawn once for the original archive study, reused across up to four matched designs. Start from the existing screen for viable pairs of differential comparators. Report represented group and design counts, including any shortfall. Do not impute missing designs or pool the two archives. The source groups, comparator thresholds, normalizations, and the earlier search for viable designs are fixed.

Use the archived frequencies and channels exactly as recorded. Confirm every predicted answer against the underlying data files and comparator expressions. One comparator reading incurs one purchase, including a within-band difference. These are deterministic identifications within an existing finite library. They cannot establish prospective wind-tunnel or astronomical performance. See [sources, normalization, archive limitations and CC BY 4.0 terms](../../probefork/data/recordings/CREDITS.md). The same attribution and license apply to derived records here.

| Input | SHA-256 |
| --- | --- |
| Airfoil paired gzip | 57975d49e53d9033a015e80b73425c031b535ba8580bc189469c71ee095329f4 |
| IRAS paired gzip | 1d147f2dd3257a3cad07954fc88329671eb5f741c36f1678c926f57fc2c7c4ff |
| 48 selected weight files | b87376968d4c8bebbe2745a3e869eb5b75100130fbf0c115d84cb45d6c42bc1a |

The last hash covers sorted lines of lowercase SHA-256, a space and file basename, joined by LF with no trailing LF, for every plan and sample NPZ from seeds 26001 through 26024.

## Episode and methods

Use the archived left and right arms as the two possible settings of the [unknown-setting task](../unknown/PROTOCOL.md). The controller sees the aligned public predictions for the current family, never the sampled name or setting. Both remain fixed. Enumerate all 32 equiprobable worlds at budgets **three and four**. The latter changes the search horizon beyond training. Include a trusted interpreter and count public specimen identification only when all surviving worlds have one name. Include unresolved cases in mean purchases. An assisted reader is told the setting after the controller stops. It can count a success when only one name remains on that setting. Neither controller sees any feedback about its interpretation during measurement.

* Deploy every Plan and Sample scalar with the existing smooth utility and full remaining-budget search. Compare to all matched untrained small initializations and a fixed hand score with coefficients (3, 1, −2). Split until budget exhaustion or no informative test. Use the same ties-to-even rounding to integer millionths at each realized decision and unrounded maxima within lookahead. Give the search routine the larger budget when available. No thresholding of any deployed score.
* Compare to a greedy entropy policy, a rollout evaluating each next action followed by entropy and replanning after the reading, and a stronger control evaluating each opening with a best fixed batch on each branch, then recomputing the best remaining fixed batch after each reading and taking its first test. Include the best single fixed batch. Skip constant measurements. For all methods and both budgets use a common priority sampled once per design by successive permutations of seven positions from NumPy default_rng(261201). Order fixed batch candidates lexicographically in this priority.
* Compute the exact optimal public and assisted success counts, minimizing purchases second, and evaluate a priority-tied cheapest tree for each. Give the entire public range over assisted maxima before and after minimizing purchases. Count how often a loss is forced even at the favorable endpoint. Also separate worlds never provable by any batch from those with an individual proof needing more than the budget and those individually affordable. The excess of affordable opportunities over the public optimum measures the cost of sharing a policy across possible worlds.
* Retain action trees, terminal survivor masks, costs, public and assisted wins per world, and input hashes. Check the exact solution independently, including all forced openings. Keep each failure and record any protocol departure.

## Reporting

Average the 32 worlds within each design, then designs equally within the original group, then groups equally within each source. Average training seeds equally and compare policies by the same draws. Report raw counts separately so uneven design counts cannot silently reweight groups.

For both sources and budgets report Plan minus initial, Sample minus initial, Plan minus Sample, Plan minus hand, Plan minus rollout, Plan minus the stronger batch control, Plan minus exact public, Sample minus exact public, plus the Plan and Sample change from three to four purchases. Use descriptive 95% percentile intervals from 20,000 paired crossed bootstrap draws. Starting with NumPy default_rng(261202), in source order draw an entire 20000-by-24 integer seed index matrix, followed by a 20000-by-number-of-groups integer group index matrix, each with replacement. Use each draw's Cartesian product and linear interpolation. Keep both budgets and all designs and policies of each group together. Include leave-one-group-out ranges. With at most five airfoil groups these intervals are sensitivity descriptions only. All statements condition on this archive, the groups, tie priorities, training pools and earlier comparator selection. There is no confirmatory endpoint or independent laboratory replication.
