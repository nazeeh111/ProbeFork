# Can the partner-credit effect be reproduced on fresh optimization runs?

## What was known

The [size-transfer experiment](../strict/PROTOCOL.md) found Paired minus Together at +0.84 percentage points on held-out direct certification, with the three-comparison interval excluding zero. The other two planned comparisons included zero. We have inspected the study and [the six-test stress evaluation](../namedsix/PROTOCOL.md). The present plan is local, prior to these new fits and limited to a conditional replication. Training and evaluation populations, software family and hyperparameters are reused. There is no new physical domain or external registration.

## Fixed experiment

Use exactly **64 new optimization seeds**, consecutive integers 17001 through 17064 inclusive. The previous twelve are excluded. Use every final fit, with no stopping based on results and no replacement seeds. A pipeline check on seed 907 and an exact comparison to previously fitted models are excluded. The replication concerns three conditions on the existing five-test, size-16 training population.

Use [the earlier schedules](../strict/data.py) unchanged with the same seed-to-stream rule. Each update presents the same 48 pairs, hidden rows, test permutations, arm orientations and independent action random numbers in all three conditions. Across updates pairs are resampled with replacement. Fit the same numerical SmolLM2 selector for 384 updates of 96 episodes with the previous [training settings](../strict/train.py), including one common scalar exponential baseline within each run. Use the released bank, independent runs per condition, identical initialization within a seed, and the exact evidence reader. Optimization and deployment use one CPU thread per process. The training reward for an episode is one if certified and zero otherwise. All three runs use the same padded calls. Record actual measurements.

1. **Together** uses its centered return.
2. **Paired** subtracts one half of the centered return on the actual opposite arm of the same draw.
3. **Rotated** subtracts one half of the centered return on the opposite slot of another draw in the same update. Draw offsets using NumPy `default_rng(91000000 + seed).integers(1, 48, size=384, dtype=np.int64)`. In update `t`, match slot zero of pair `i` reciprocally to slot one of pair `(i + offset[t]) % 48`. Every episode participates once. Duplicate apparatus draws are possible and retained. The assignment is independent of the actions. This changes alignment, retaining the multiplier form, intervention exposure and pairing structure.

## Fixed evaluation and uncertainty

The endpoint is the [original size-transfer direct certification rate](../strict/PROTOCOL.md) across the 195,072 ordered pairs with 12, 14, 18 or 20 rows. Within each pair, average uniformly over arms, all rows of the corresponding arm, and all 120 common priorities. No oracle continuation in this endpoint. Use final weights and the [same float32 deployment rule](../strict/evaluate.py). Keep the 16-row evaluation, per-size direct performance, optimal continuation after a policy opening, switching, replanning, and other contrasts descriptive.

Two planned comparisons on the endpoint are Paired minus Together and Paired minus Rotated. Average paired differences over all 64 seeds. Use 50,000 common paired bootstrap draws from `np.random.default_rng(147523).integers(64, size=(50000, 64))`. Report the 0.0125 and 0.9875 quantiles (linear interpolation) of mean differences, a Bonferroni choice for two two-sided comparisons at family level 0.05. These intervals are approximate, conditional on the fixed populations. Report positive, tied and negative seeds, the median difference and every paired value. Do not combine with the earlier twelve, select favorable strata or treat measurement decisions as independent samples.

We will call the earlier directional effect replicated here only if the Paired minus Together interval is wholly positive. Claim evidence for correct partner alignment only if both intervals are wholly positive. A failure to exclude zero is inconclusive about equivalence. An effect against one particular rotated control cannot establish a unique causal mechanism.

## Artifacts

Retain the schedule seeds and array digests, exact choices, per-episode rewards and credit, the clipped first gradient, optimization logs, final weights and evaluation records. Confirm both original conditions against an earlier full run before collecting new results. Recreate the random inputs from the specified streams during the replay. Check the released results with a separate implementation.
