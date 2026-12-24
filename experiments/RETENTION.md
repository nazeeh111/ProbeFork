# Can a policy improve without losing any of the cases it already resolves?

This retrospective analysis follows the primary study, one-step lookahead, last-step interventions, and per-case diagnosis. We already know the aggregate gains, the changes at the final decision and the recorded trajectories. We fixed the following comparisons before computing the full set-retention results. These exploratory diagnostics use existing data, including the optical replication panels. They are not a new replication of learning.

## Units and information

Work with all 16 single-menu archives under `results/lookahead/paths`. Use the scored left and right variants of the four study cohorts at both budgets, every candidate, every seed and every single base method. Do not treat individual episodes as independent trials. Keep the same deployment layout, inputs, deterministic exact reader, tie order and restriction to splitting tests. Hold the measurement menu, model class and budget fixed within a comparison. Do not conflate a policy change with granting a new detector or broadening the set of possible faults. The controller never observes the true row index.

Each incumbent is a pure function of public predictions, the set of possible rows and remaining budget. It induces a set $I$ of candidate truths on which it obtains a valid singleton or complete tie certificate. Compute this set by simulation on the public table, never by testing a supplied truth. For any new policy report its additions and losses relative to $I$, averaged with the original weights. Recover $I$ and the ordinary rollout’s actions exactly from the existing paths as a check on numerical layout.

## Four comparisons

1. **Ordinary rollout** tries each legal first test with incumbent continuation. It takes the test certifying most rows in simulation, then prefers better balance and lower test index. Replan after the real reading. Standard policy improvement gives a total success guarantee on each uniform menu. The identities of the successes may change.
2. **Preserving rollout** runs exactly the same simulations but rules out any action whose simulated success set fails to include every current incumbent success. At each new state use the incumbent’s success set from that state. The incumbent action is feasible. By induction the new rule keeps every originally certified row. Check terminations, every acquired answer and the actual sets including conclusive ties.
3. **Exact retention first** lexicographically maximizes the number of successes retained from the root set $I$, then the total count. Its first component must equal $|I|$. It bounds the total count achievable by any policy preserving all original successes.
4. **Exact count first** lexicographically maximizes total count, then retained successes. The difference between $|I|$ and this second component is the smallest number of regressions forced by the optimal count. In both exact calculations use the original root set on every branch. They serve as references. No exact planning values enter the two rollout policies.

## Quantities

For each method report the proportion certified before and after planning, added cases, dropped cases as a share of **all** trials, the proportion of menu and seed combinations with a loss, and the cost of full protection in certificate rate. Verify that the two exact references agree on whether protecting all cases can coexist with the optimal total. Check the correspondence with exact constrained single-row prices on sample panels. Report expenditure for the two rollout policies. A lack of regressions says nothing about the cost of individual cases.

Emphasize paired numerical selection on the primary and replication optics. Estimate descriptive 95% percentile intervals for losses and gains using 10,000 draws resampling training seeds and systems as crossed axes with paired budgets, arms, policies and true rows. Use analysis seed 721013. Give two separate conditional stress cohorts equal weight over arms and rows within each, with emphasis on the original screening budget. The analysis conditions on the generators, original training pool and stored policies. It cannot establish superiority under a changed fault or error model.
