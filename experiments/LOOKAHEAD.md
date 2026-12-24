# Supplemental planning study

The first main evaluation tranche and independent learning replication were available when this extension was designed. On optical systems a one-step rollout using entropy for its continuation was competitive with the learned policies. The question here is whether the trained selector is useful as a model of good future choices, including when the current choice requires more than matched pair statistics. This is exploratory. Nothing here changes the two main comparisons.

## Planning rule

Let a deterministic base policy map a public table, survivor set and remaining budget to a splitting measurement. For every candidate first test, simulate both possible outcomes, then simulate the base policy for the remaining budget. For each branch count how many initially possible rows that policy eventually certifies. Use the total to rank first tests. Break ties by the more balanced split in row counts, then the lower index. After receiving an actual reading, repeat the entire procedure. With multiple base policies take the largest simulated count **separately on each branch**. The algorithm does not read any optimal values. Computation on public predictions is free in the measurement budget.

A one-step rollout weakly dominates each supplied base on whole-system expected success. Induct on the remaining budget. A replanned continuation does at least as well as the highest simulated base value on each child. Maximizing their sum includes every base policy's initial choice. A policy can still lose on individual hidden rows. The guarantee concerns number certified, without a cost tie-break. It gives no guarantee about the probability of switching roots. This is standard policy improvement with model access.

## Comparisons

Use both refined arms and both budgets of the main optical cohort, the two disjoint-root stress cohorts and the independent optical replication cohort. Use every main seed, no choice of checkpoint or teacher based on held-out scores. The replication cohort here is an additional evaluation of the main weights. It is separate from the learning replication's fresh weights.

Compare a single base from each of the following.

* Greedy row entropy, class balance, EC².
* An entropy policy that prioritizes immediate certifications on the last step.
* The initialized SmolLM2 numerical selector and its paired, conventional, ordinary and restricted-feature counterparts.

Also compare portfolios of four policies. One uses all four classical bases. The other replaces class balance with the paired learned policy. Within one-step planning, all rules have the same number of candidate measurements at a given public state, but the costs of scoring them differ. These are model-based lookahead comparisons. Report overhead separately. Use a finite graph of public survivor states to batch the computation. Only values of the fixed base policies supply the planning scores. Check the entropy rollout against the original implementation, the policy-improvement inequality on every system, and the trajectories independently.

Report resolution, measurements, and root-choice value relative to the strongest possible shared first move, using the same row, system and budget weights as the main study. Contrast the paired single-base rollout with entropy, the last-step heuristic, its conventional counterpart and the raw paired selector. Compare the two portfolios. Use descriptive pointwise intervals with the main crossed resampling scheme. Keep the two named stress horizons explicit.
