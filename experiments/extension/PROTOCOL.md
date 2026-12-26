# Does training with a constant setting have to fail?

## Timing and estimand

The [source intervention](../structure/PROTOCOL.md) came first. We have seen its held-out aggregate results. On one-copy aperture pairs, training with Fixed settings scored 13.57% (Plan) and 12.20% (Sample), far below training with the circuit settings allowed to differ. In the same data a manually chosen count-sensitive rule did better than a manually chosen rule that ignored the repeat count, despite agreement on every Fixed cell. This comparison motivates a follow-up. We make no claim of an external registration or a blind primary test on those earlier instruments. The extra study chooses one parameter transformation after those findings and before generating a new population or evaluating the transformation on the fitted heads. The model files already exist. There is no optimization, validation search, checkpoint selection or adaptation to new readings.

The question is whether a specified extrapolation can change performance while preserving every possible Fixed training score. A success would show a role for structure supplied by the analyst. It cannot show that a learner inferred that structure from the constant-setting data. The supplied repeat count measures exact overlap of surviving names across settings.

## One rule

Keep all three-step planning, feature, clipping, deployment tie and interpretation conventions from the source intervention at **one copy** per setting. In a cell with $s$ worlds, $n$ names and $r=s-n$ repeats, the learned terminal preference per world is

$$
  3\tanh(4[a/s+2br/s+c]).
$$

Set $\eta=b+c$ and map $(a,b,c)$ to $(a,-\eta,2\eta)$. This is the unique transformation preserving the original two visible coordinates $(a,\eta)$ and making the preactivation numerator independent of $s$ at fixed $n$. The new numerator is $a+2\eta n$. On a Fixed population $s=2n$ at every nonempty cell, so the two preactivations agree exactly over the reals. Check the identity by exact rational arithmetic on every $n=1,\dots,16$ and report maximum discrepancy of the deployed floating-point scores. Also check the unmodified gradients at the archived first and last steps and how much $b-c$ changed from initialization on Fixed. The Adam coordinates receive identical gradients in exact arithmetic on Fixed and start with the same optimizer moments. A near-invariant difference is expected there. Check all 48 fits without excluding any. The reported transformation uses the binary64 sum for deployment, with no other adjustment.

Run both archived learning algorithms Plan (integrated) and Sample (sampled REINFORCE) for all 24 paired seeds 27101 through 27124. For each, evaluate the original Fixed and Circuit heads, the transformed Fixed head, and the same initial head before and after the transformation. The last two are shared across both algorithms. Also report the original hand and flat controls, the best common opening with optimal continuation, and the exact public optimum. Keep the search and final public evidence checker fixed. Call the transformed policy Extended and the transformed initialization Extended start. Do not change any arm based on observed scores.

## New deployment population

Construct 320 fresh optical pairs from consecutive seeds beginning at 147000000, with a cap of one million candidate banks. Use the same positive-aperture generator, procedure and conflict rule as the preceding [training-input study](../structure/PROTOCOL.md). Include the 53 previous catalogs used for exclusion there plus its new training and evaluation catalog, every training-control column bank in that study and all earlier accepted systems in this new test. Apply the same system and table fingerprint rule. Record every candidate bank and skip reason. No policy score enters acceptance. Do not sample more systems in response to the results.

Within each accepted pair use the same first-tie order on both arrangements for every policy. Generate one `numpy.random.default_rng(261421).permutation(7)` per pair in sequence from a single generator. Each pair contributes all 64 possible worlds, once. There are 20,480 trials per head with up to three purchases. Retain the readings, trees, terminal sets, costs and public outcomes. Verify the full two-setting sign criterion for every head, and tabulate the actual terminal sign mistakes separately from accepted public claims. No advantage can be attributed to an improved verifier because all heads use the same exact one.

## Six directed differences

In each of Plan and Sample report **Extended minus** (1) original Fixed, (2) Circuit, (3) Extended start. Differences are in mean probability of public identification. Give the two-sided 99.1667% percentile interval for each of these six comparisons (linear quantile endpoints $1/240$ and $239/240$). Use 20,000 paired crossed bootstrap replicates, resampling optimization seeds then complete test instruments with replacement. Obtain the two index matrices of shape (20000,24) and (20000,320) sequentially from one NumPy default generator with seed 261422 and int64 indices. Take the product of draws within each replicate. Reuse draws throughout. Do not resample individual names or arrangements. This Bonferroni adjustment concerns only the six stated differences on the new systems.

Give gains and losses on individual trials, counts of positive and negative seed differences and the mean purchases. Apply the same descriptive tolerance of ±1/512 only to the Extended minus Circuit comparisons. A confidence interval containing zero does not establish practical agreement. If both Extended and Circuit tie on many individual instruments, retain all ties. Intervals are conditional on the chosen training pools, problem generator, uniform prior, search routine, intervention and shared tie orders. No separate claims are planned for subsets of the deployment population.

