# Does circuit structure matter for transfer to diffraction?

## Motivation and timing

The [placement study](../placement/PROTOCOL.md) found a high public identification rate when a three-parameter score learned on simulated circuits was combined with exhaustive three-step planning. A simple hand-written score was at least as good. Can we attribute success to the physical structure of the training data?

A three-seed review pilot used the original pools and the first three Plan seeds. On the original aperture pairs, training on shuffled predictions yielded 7,345 of 20,480 identifications for each seed, matching the original fits. Training on random binary columns gave 7,344, 7,344 and 7,345. Results were less alike after duplicating setting labels. This is exploratory information already known when designing this experiment. There is no external registration. We fix the five factors below before generating the new training and evaluation populations or optimizing weights on them. The procedure, architecture and much of the code are intentionally shared with the earlier study.

## 1. Populations

* Training uses 1,024 **new** circuit instruments. Begin at seed 145000000 and take the first eligible libraries from the same generator as `experiments.unknown.data`, with `domain="circuit"`, `mode="train"`, `kind="paired"`, `n=16`, `m=6` and `budget=3`. Keep both seven-test upgrades in left-right order. Never screen these circuits by performance. Exclude prior system and menu fingerprint collisions, including any in the new training stream.
* Evaluation uses 320 **new** positive-aperture placement pairs beginning at seed 146000000. Follow the exact [acceptance rule](../placement/DATA.md), including conflict of first choices. Use the first accepted placement from each bank in order. Exclude previous systems, the training systems and preceding test systems. Also reject a physical test instrument if one of its prediction-table invariants matches any training control. Log every bank and the reason for each exclusion.
* Use the 47 older catalogs in [the calibration protocol](../temperature/PROTOCOL.md) plus that study's six new catalogs for prior exclusions. Recompute according to the earlier fingerprint rule. Use seeds in order, at most a million attempts for either population. No fitted policy can be used during sampling.
* All 16 names in both equally weighted settings of both arrangements count. There are 20,480 evaluation worlds per fit. Each episode, including those with repeated labels, receives at most three measurements. Evaluate both original and two-copy descriptions of exactly the same systems. The copies supply no extra trials. No inference about unscreened problem frequency is possible.

## 2. Four training inputs

Each training pool is an array of shape (1024,2,7) of unsigned 16-bit columns represented as int64. Low bit is name 0. One common pool per condition across optimization seeds.

* **Circuit** is the exact original response array under both possible settings.
* **Shuffle** preserves the ordered pair of bits for each test under the two settings, up to one permutation of names per test. Use `np.random.default_rng(261410)` and `permuted` on the last axis of a broadcast `arange(16)` of shape (1024,1,7,16). Use the resulting old name for each new name in both settings. This preserves every test's cross-setting contingency counts. It randomizes the attachments across different tests.
* **IID** uses `np.random.default_rng(261411)`. Generate independent uniform int64 columns in $[0,65536)$ of shape (1024,1,7). Repeat them for the second setting, then sample 1,024 int64 indices independently in $[0,7)$ and a separate vector of 1,024 int64 replacement columns. Replace the selected column of each second setting. Where the replacement was identical, redraw those replacements, in order, until they differ. No diagnostic coverage or alignment filter. The input retains one setting-dependent measurement, uniform identities and the original problem dimensions. It contains no gate information.
* **Fixed** repeats the first circuit setting exactly in both positions. This removes calibration variability without changing the encoder, number of worlds or prior over names. It can also change attainable rewards and early stops. It is a control for training with only known responses, with no claim that one isolated physical attribute has changed.

The important training-data symmetry is visible before fitting. For a nonempty Fixed cell, every surviving name has both setting labels. Thus $2r/s=1$ in the scalar head. Holding $a$ and $b+c$ fixed is sufficient to keep every training score unchanged, including hypothetical descendant scores. This need not hold in a test cell. We will check the score invariance and report the two-setting sign certificate separately from smooth action quality.

## 3. Two optimizers with matched training schedules

Reuse the two original training rules, `plan` (exact integration over the controller's action and reading distributions) and `sample` (sampled REINFORCE). Use all optimization seeds 27101 through 27124. In all eight conditions use `experiments.placement.model.actors`, `geometry` and `schedules(seed)["natural"]`, then `experiments.placement.train.learn` unchanged. All use public identification reward, the same float64 scalar policy, three-step lookahead, initialization, 384 Adam updates at 0.005, 32 presented systems per step and gradient clipping at one. The data interventions share the full index, name and action-noise draws per seed. Sample executes both settings of the same uniform name with independent action noise. Plan integrates instead. Report CPU times, actual purchases, per-seed draws, losses, gradients and coefficients. Equal optimizer updates are not equal computational cost between optimization methods. Comparisons below always hold the optimizer fixed.

Store all 192 fits and close the training inventory before any held-out scoring. No early stopping or checkpoint selection. Model development tests may use earlier data. The new training data may be used for data integrity and numerical verification. All new test outcomes are withheld until closure.

## 4. Deployment

Use fixed weights, the earlier public truth criterion, full lookahead and the exact report writer. Round each action score to the nearest millionth with ties to even at the current choice, propagating unrounded maxima for future choices. Stop only when no test splits the current survivors or the budget runs out. Generate one shared priority for each test pair with `np.random.default_rng(261412)`, calling `permutation(7)` once per pair in order. Keep it throughout all trajectories and conditions. For two copies, use the exact [duplication protocol](../refinement/PROTOCOL.md) with masses $2s$ and repeats $2s-n$ where $n$ counts distinct surviving names. Keep public success based on $n=1$ only.

Report the untrained small-initialization scalar network for each seed, the hand score $(3,1,-2)$, the best shared opening count with unrestricted continuation and the exact public optimum. The latter counts are independent of multiplicity. Save each selected tree and every trial's terminal set, charge and public success. Give success, purchase cost, switch rate and sign certificate. Add a descriptive invariance check with $(3,0,-1)$, which has the same $a,b+c$ as the hand score. These two untrained rules have identical analytic scores on the Fixed training population. They can differ when a world loses one of its labels.

## 5. Paired estimates

Let $P_{m,t}(d)$ denote the public identification probability with optimizer $m$, input $t$ and $d$ copies per setting. Each system contributes its full count divided by 64. Give these four primary contrasts for **each** optimizer, always control minus Circuit.

1. $P_{m,\mathrm{Shuffle}}(1)-P_{m,\mathrm{Circuit}}(1)$.
2. $P_{m,\mathrm{IID}}(1)-P_{m,\mathrm{Circuit}}(1)$.
3. $P_{m,\mathrm{Fixed}}(1)-P_{m,\mathrm{Circuit}}(1)$.
4. The change from one to two copies in contrast 2, taking the two-copy contrast minus the one-copy contrast.

Use 20,000 paired crossed bootstrap resamples. Generate a single int64 index array of shape (20000,24) over optimization seeds using `np.random.default_rng(261413)`, then (20000,320) over whole test instruments using the same stream. Draw uniformly with replacement on each axis, apply their Cartesian product and reuse the indices in all comparisons, keeping both arrangements and every name together. Use linear interpolation at 0.003125 and 0.996875 to give two-sided individual 99.375% intervals over the eight comparisons. Report per-seed differences, counts of systems and individual identities gained or lost, including any result opposite to the pilot.

For differences in identification rate at one copy, define a **descriptive practical tolerance** of $1/512$ in probability, one public proof per eight complete 64-world pairs on average. This is a design choice motivated by the earlier effect sizes, not a universal scientific standard. Flag whether the whole interval is inside this tolerance and whether it excludes zero. Both can hold simultaneously. An interval crossing zero by itself does not establish similarity. Give unrounded data so readers can choose another tolerance. No tolerance decision for interactions. Intervals are approximate and conditional on the four shared training pools and the generator. They do not estimate training-pool variability or establish equivalence on other deployments. Independent checks within the project will cover the source interventions, fit schedules, measured test responses and reported comparisons.
