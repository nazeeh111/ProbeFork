# Does pairing change what a direct policy learns under full profile matching?

## Timing and populations

This is a retrospective follow-up to the [main study](../PROTOCOL.md), [finite census](../CENSUS.md) and curriculum and partner-assignment studies. We know the census and the performance of previously trained selectors. An audit showed that none of the 1,536 original training pairs or 320 primary transfer pairs matched the indexed profile of every fixed batch. We also saw that the ordinary-menu control outperformed the conventional matched-menu fit on average. This plan precedes fitting any of the new policies. There is no claim of external preregistration, independent population discovery or an untouched validation sample.

Use **all** [census records](../../results/census/population.tsv). Both arms have five binary tests and distinct complete signatures. They match the labeled counts of each single test and pair, and every indexed batch profile. Only one column differs and the two optimal first-action sets are disjoint at three purchases. There is no requirement for the fixed sets to identify the same names. Every verified success is a unique identification on this population.

Training uses the 1,560 weighted records of size 16 representing 161,280 ordered support pairs. Evaluation holds out all other sizes, with 195,072 ordered pairs in aggregate. The primary endpoint gives every ordered pair the same weight, then gives each arm, each case within the arm and each common priority permutation equal weight. Report each size 12, 14, 18 and 20 separately and size 16 as a training-distribution diagnostic. Different sizes preclude a relabeling of the full response table across the split. Subproblems, features and related structures can recur. The test checks generalization in population size under a fixed number of tests and fixed budget. Circuit and aperture realizations implement the same tables by construction. They do not independently establish domain transfer.

## Five training conditions

Use the numerical SmolLM2 adapter and 34-input scorer from the main study, three purchases, 384 updates of 96 episodes, global norm cap one, Adam at 0.005 and entropy coefficient 0.005. The scalar baseline starts at 0.5 and tracks batch mean reward with step size 0.05. The own-return multiplier is the centered reward. A paired-return multiplier additionally subtracts half the opposite centered reward. Apply the same architecture, trainable coordinates and padded calls in every fit. Retain the final checkpoint. Report actual measurements separately.

At each update draw 48 size-16 records with replacement using the census weights. Independently choose a fair arm order, uniform hidden row shared by both arms and uniform permutation of the five columns shared by both arms. Align the rows by old word, then ordered answer on the last test, giving consistent roles within the old doubletons. Use independent action Gumbels. Do not pass a slot index, arm, row, optimal action or sibling observation to the scorer. The disjoint-opening filter uses the oracle when defining the population.

| Condition | Menus and batch | Policy-gradient multiplier |
|---|---|---|
| Together | Both arms in the same update | Own |
| Apart | Move the second arm of each draw forward by 192 updates, wrapping around | Own |
| Paired | Same as Together | Paired |
| Restricted | Same as Together, zero input coordinates 20 through 31, zero-based | Paired |
| Replaced | Replace the two added columns as specified below, same batch structure | Own |

**Apart** permutes complete exogenous draws, including the row, menu, column permutation and Gumbels. Every such draw occurs exactly once in each scheme. The right-hand draw in each slot comes from a different update, with dependence across the half-run lag. The number and values of purchases may change with learning. This controls the multiset of exogenous draws, not their order or the adaptive trajectories.

**Replaced** keeps the four old columns, both original refinement partitions, the number of ones on the new detector, and every old doubleton's new answers. At each representative fix two different completions from the remaining singleton assignments, drawn uniformly without replacement from all assignments of the prescribed weight. This set includes the originals. Use NumPy default_rng seed 20261220, in file order. Keep that control library fixed for all seeds. Do not remove accidental matches. Report the actual incidence of pair matching, all-profile matching and opening conflicts. This changes both selection for conflicting openings and stronger matching conditions. It cannot isolate either factor on its own.

## Endpoints and evidence

Use fresh optimization seeds 1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063 and 1069. Use independent NumPy streams seeded at 83,000,000 plus the optimization seed. Retain the sampled systems, orientations, rows, priorities, actual noise, gradient for the first update, measurements, reward and multiplier of every episode. Verify identical input schedules or their prescribed permutations. A separate eight-update pilot at seed 907 checks implementation and is excluded.

Use the [census convention](../CENSUS.md) for deterministic deployment. Score each distinct feature vector once with a CPU float32 logit. Resolve all exact ties by the common column priority at each later step. Score all 120 priorities and all hidden rows. Include new initializations, entropy, greedy entropy with an exact final purchase, one-step replanning and the exact reference. Report the value of the chosen opening with perfect continuation, complete direct certification and complete certification with replanning. Include the per-pair optimal shared first action with separate optimal continuations.

The three planned contrasts on **held-out direct certification** are Together minus Replaced, Together minus Apart and Paired minus Together. Average over optimization seeds. Use 20,000 paired seed bootstrap draws from NumPy default_rng seed 88973, with two-sided percentile intervals at $1-0.05/3$ for the three planning contrasts. Report seed differences. All other comparisons are descriptive, with pointwise 95% seed intervals where shown. These quantify optimization variation conditional on fixed training and evaluation populations. The census is finite and exhaustive, so no resampling of records or permutations. Do not pool these effects with the primary optical estimates.
