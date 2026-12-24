# Secondary check of early training signal

The exploratory [main comparison](PROTOCOL.md) fixes a uniform inclusion probability of 1/2 and a constant reward baseline of −1. A difference between row and count exploration may reflect these choices. In particular, a uniform random subset rarely reproduces a small survivor set. A row policy with a sparse inclusion prior could receive useful feedback even without sharing samples. With a different baseline, invalid proposals can change the policy even before a first acceptance.

This secondary design was added during training, after the eight-update training-only check on seed 107 and after seeing the first acceptance times from the first seven primary training runs (through row 113). Among those runs both row learners received no accepted report. The two count learners received a first acceptance at episodes 50 and 193. No outcome on the held-out cohorts from this study had been scored when this extension was defined. The original comparison, schedule and checkpoints stay fixed.

## Interventions

Cross count versus row grouping with the following factors. Keep all 12 seeds, final checkpoints, parameter shapes, training libraries, sampled indices, hidden rows and random streams from the main comparison. Replay the unmodified count and row runs in a second training loop. Keep and evaluate every new condition on the **320 original optical systems** with both arms, both budgets and every possible row. No score on another cohort will inform model or seed selection.

* **Uniform** uses inclusion logit zero everywhere. **Sparse** uses the same initial inclusion logit $-\log(n-1)$ for every count, corresponding to probability $1/n$. This anticipates a small report, without encoding which candidates might survive.
* **Fixed** subtracts the constant −1 before multiplying by the score gradient. **Moving** subtracts a separate return average for each budget. Each average starts at zero and moves 5% toward the current batch mean after updating. The entropy coefficient stays zero. All-invalid batches can now have nonzero sampled gradients.

There are four designs and two exploration policies each. Uniform/fixed is the original count-versus-row comparison. Preserve its scores and validate that the alternative implementation reproduces the original per-update traces and final weights. Use one additional log per new condition and seed, including the complete sampled training trajectories. Reproduce reported outcomes independently and compare count minus row with descriptive 95% crossed-bootstrap intervals. Use certification as the focal outcome and report the same diagnostic rates. Use seed-level and apparatus-level resampling as before. Report signed reward, the frequency of unsupported claims and whether the conclusions depend on the design.

## Conditional calculations

For inclusion probability $p$, group count $K$ and $F$ groups among the rows consistent with all readings, the probability of the exact mask at initialization is $p^F(1-p)^{K-F}$. In the count and pattern conditions every survivor shares one group, so $F=1$. In row exploration, $F$ is the number of survivors. Under the fixed baseline, the probability of no signal on the unmodified initialization stream uses this factor times $L/(m+2)$ for each trial. The uniform conservative silence bound does not apply to the sparse alternative. Neither silence calculation holds for the moving baseline after a first batch. Compare initial probabilities and empirical frequencies without interpreting twelve optimization runs as a precise population estimate.

