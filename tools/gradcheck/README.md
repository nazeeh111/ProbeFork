# Do matched returns reduce policy gradient variance?

The [four-setting experiment](../../experiments/QUARTET.md) and the [stochastic-gradient study](../../experiments/VARIANCE.md) compare estimators on common trajectories at fixed parameters. The quantity of interest is the trace of the minibatch gradient covariance before clipping or Adam. A [separate trial](../../experiments/PARTNERS.md) changes the assignment rule throughout training and measures transfer. These are independent implementations within the same project.

## Why the gradient of a single episode can mislead

In this construction two assignments have disjoint optimal openings within every pair. The four menus themselves stay fixed, as do the row, actions and outcomes. The coefficient is 1/2. Order the settings as 0, 1, 2, 3. A permutation such as `2301` sends 0 to 2, 1 to 3, 2 to 0 and 3 to 1.

| Stochastic policy | Conventional | `2301` | `3210` | Matched quantities on the two assignments |
|---|---:|---:|---:|---|
| Binary choice of fixed trees | 268 | 183 | 311 | Law of tree choice, reward and partner reward |
| Deterministic optimal continuations | 556 | 575 | 511 | Joint reward law |
| Randomized optimal continuations | 748 | 751 | 735 | Law of first choice, reward and partner reward |

These are exact variances of the four-episode average multiplied by 65,536. The mean ascent gradient is 1/64 throughout. For the binary example, **every individual contribution gets less variable**, from 536/16,384 to 515/16,384. Yet the average gets more variable under `3210`. The cancellation depends on cross-episode terms.

The first choice is a fair logistic coin at parameter zero. The second and third policies attain the optimal number of certificates conditional on their chosen first test. For the third, each episode uses independent auxiliary coins to break ties. The continuation law is fixed in the parameter. Its conditional entropy has zero derivative.

[The scalar check](exact.py) evaluates all nine partner assignments and the conventional estimate in exact arithmetic. It also computes the change from conditional moments. It verifies all batch profiles and the labeled matching laws up to order 5 by expanding the parity lifts. At higher orders the reversal persists after buying the auxiliary bits. Those bits can themselves be optimal common openings. The [receipt](evidence/exact.json) contains all the gradient variances, individual success sets and joint laws.

```sh
python -B -I -S tools/gradcheck/exact.py
```

## Reconstructing the neural comparison

Run the remaining commands from the repository root with [the research dependencies](../../docs/reproduce.md). Use fresh local cache directories for a full rerun. Interrupted jobs may reuse complete cache files you generated and trust. A cache supplied by someone else provides no independent re-execution.

```sh
python -B -m tools.gradcheck.neural work/new-quartet
python -B -m tools.gradcheck.verify_neural work/new-quartet
```

[The replay](neural.py) uses the [separate context checker's](../check_contexts.py) Python features and numerical actor. It traverses all four menus separately and differentiates local log probabilities and entropy over all 28,033 parameters. It uses the full parameter gradients at every terminal history. [The comparator](verify_neural.py) checks the archived row and action maps, feature arrays, score derivatives through their Gram matrix, individual assignments, cycle reversals and summaries.

The [neural receipt](evidence/quartet.json) covers 36 checkpoints and 324 assignments. The paired model at seed 179 is the only one that reversed signs on the two disjoint matchings. These two matchings have different joint success probabilities. A retrospective comparison then held every setting's distribution over partner identity fixed.

Draw one assignment uniformly from a list of four, independently of the trajectories. The lists `[2301,2301,2301,3210]` and `[2301,2301,2310,3201]` give every episode the same probability of each possible partner. Even the complete individual gradient laws therefore agree. For seed 179, the trace increases by **0.897%** under the first list and decreases by **0.355%** under the second. Only the reciprocal cross term changes. This is an existence result at selected weights on a constructed example.

## Checking the larger gradient study

The archive check verifies the entire roster, scalar baselines, possible joint reward counts, quadratic moments and implied gradient lengths. It recalculates each row of both tables. The bootstrap uses 10,000 literal crossed samples of optimizer seeds and independent pairs of minibatches, with separate draws of these pairs at each budget. It preserves common optimizer seed draws and common sampled trajectories across estimators. A supplemental contrast divides the paired trace minus the shuffled trace by the conventional trace. It forms the difference inside each resample.

```sh
python -B -m tools.gradcheck.verify_variance
```

The following entries are percentage changes in the estimated variance trace relative to coefficient zero, with descriptive 95% intervals. Negative values mean lower variance. Equal weighting averages the traces over the two budgets **before** forming the ratio. The [source table](../../results/variance/variance.csv) also gives the estimated minimizing coefficients.

| Frozen weights | Paired, 3 tests | Paired, 4 tests | Paired, equal weights | Shuffled, equal weights |
|---|---:|---:|---:|---:|
| Initial | −16.55 [−22.66, −10.06] | +8.81 [+1.50, +16.31] | −3.67 [−8.71, +1.47] | +8.00 [+3.28, +12.59] |
| Paired training | −1.42 [−6.33, +3.76] | −5.15 [−10.50, +0.47] | −2.39 [−6.15, +1.73] | +24.82 [+20.89, +29.11] |
| Conventional training | −3.50 [−8.18, +1.47] | −12.33 [−19.72, −4.87] | −5.78 [−9.99, −1.58] | +26.24 [+21.79, +30.83] |

The matched estimator had lower estimated variance than the shuffled estimator in **all 72 panels**. Each panel is one seed, checkpoint type and budget. They share sampled trajectories. At initialization, both controls lowered variance at three tests and raised it at four tests on all twelve seeds. The mean products of paired rewards centered at 0.5 were positive at both budgets, 0.0902 and 0.0550. Centering at a fixed baseline can leave a nonzero mean, so these products are distinct from reward covariances. None of these estimates measures the variance of an optimizer step.

To verify the provenance of draws and gradients as well, run the following independent replay. It is slower than rescoring. Use compatible CPU arithmetic for the trace checks. The sampler expects the published catalog, activation bank and weights.

```sh
python -B -m experiments.native
python -B -m tools.gradcheck.replay work/new-gradient
python -B -m tools.gradcheck.verify_variance --replay work/new-gradient --compare-bootstrap
python -B -m tools.gradcheck.probes work/new-gradient
```

[The replay](replay.py) shares the numerical actor and native feature routine. It independently reconstructs Gumbel draws, legal moves, observations, certificates and terminal returns. It differentiates every minibatch five ways. Besides the conventional gradient, each of the two treatments gets both a directly differentiated loss and a gradient for its control term. The resulting five-vector Gram matrix checks both treatments against the archived three-vector calculation. Different floating-point reduction orders can give small discrepancies. The [comparison](verify_variance.py) requires identical traces, pilot rewards, baselines, reward products and threshold indicators. It checks relative discrepancies below $10^{-4}$, normalizing Gram entries by the two gradient-difference norms. For the first-batch discrepancy diagnostic the comparison is absolute.

The optional `--compare-bootstrap` flag compares all 300,000 independently resampled moment values against the weighted computation in the original experiment. For a shorter diagnostic omit that flag and add `--seeds 101` to the replay and verification commands. It compares all six panels for one seed and skips the full tables. The full study keeps its training library and baseline pilot fixed during uncertainty calculations. The reported threshold frequency uses a pre-clipping norm greater than one.

The [full replay receipt](evidence/variance.json) covers 9,216 minibatches and 46,080 gradient vectors. The original draws, decisions, terminal rewards, pilot success counts, baselines, reward products and norm threshold indicators all matched. The maximum standardized error in any five-vector Gram entry was below 4.34 × 10⁻⁶. The maximum absolute discrepancy in any tabulated estimate or interval endpoint was below 1.73 × 10⁻¹⁵.

The shuffled comparator uses nonzero cyclic shifts. Four of 128 shifts for three tests and two of 128 shifts for four tests happen to be reciprocal. Among 6,144 shifted pair positions per budget, one and six respectively land on the same circuit via repeated sampling. Only one of those seven also repeats the same hidden row.

### Independent derivatives

The [NumPy calculation](backward.py) applies the chain rule by hand for the first minibatch in each panel. It covers both low-rank matrices, the readout, and both weights and biases of the two scoring layers. It differentiates through both normalizations, the interpolation, action probabilities and local entropy. It uses Python features and the separate context implementation to recover the original sampled actions and checks their trace hashes. The returns and baseline are held fixed during differentiation.

```sh
python -B -m tools.gradcheck.backward
```

The [derivative receipt](evidence/backward.json) covers 216 complete gradients. The largest relative vector discrepancy against double-precision automatic differentiation on the same paths was below 1.51 × 10⁻¹⁴. The largest relative discrepancy in length against the single-precision run was below 1.17 × 10⁻⁵. The archives store lengths and inner products. Full gradient vectors are computed locally.

## Changing the partner assignment throughout training

### An exact check with repeated settings

Take two independent draws on each of two settings from the binary example. All four share one uniform hidden row. Use the trial's order L1, R1, L2, R2. The reciprocal and cycle rules preserve each episode's entire joint distribution with its partner **even conditional on the row**. This follows by exchangeability of the two draws from the opposite setting. The partner's draw number is hidden.

| Settings | Conventional | Reciprocal | Cycle | Average |
|---|---:|---:|---:|---:|
| 0, 2, 0, 2 | 332 | 247 | 311 | 239 |
| 0, 3, 0, 3 | 1,356 | 1,399 | 1,335 | 1,327 |

Entries are exact variances of the four-episode average times 65,536. The mean is 1/64 throughout. For settings 0 and 3, the reciprocal rule increases variance while the cycle reduces it. Individual variances fall from 536/16,384 to 515/16,384 under either rule. This is a retrospective calculation on the constructed example, separate from the empirical training trial.

To see why the ordering changes, write $X$ for the score vector, $Y$ for the centered reward, and $\Delta$ for the first draw minus the second on one side. Let $G_A$ denote the average rule's ascent gradient. For reciprocal and cyclic assignments respectively the gradients differ from $G_A$ by

$$
-\frac{\alpha}{8}\left(\Delta X_L\,\Delta Y_R \ \pm\ \Delta X_R\,\Delta Y_L\right).
$$

Each residual has conditional mean zero given the system, truth and unordered pair of trajectories on each side. Subtracting the average rule's covariance from either single-partner covariance therefore gives a positive semidefinite matrix. Subtracting the two expected squared residuals gives

$$
\operatorname{tr}\mathrm{Cov}(G_{\mathrm{reciprocal}})-
\operatorname{tr}\mathrm{Cov}(G_{\mathrm{cycle}})
=\frac{\alpha^2}{4}\,\mathbb E[v_L^\top v_R],
\quad v_s=\mathbb E[X_sY_s\mid\text{system, truth}].
$$

Indeed, $\mathbb E[\Delta X_s\,\Delta Y_s\mid\text{system, truth}]=2v_s$ by independence and conditional mean-zero scores. The two sides are independent given the system and truth. The common per-episode entropy contribution cancels in the residuals. This identity holds at fixed weights for one block of four. For a mean over independent blocks with the same distribution, divide the right side by the number of blocks.

The [exact enumeration](repeated.py) checks the conditional laws, both residuals and all relabelings over 256 equiprobable draws for each row of the [table of results](evidence/repeated.json). Run it with Python's standard library.

~~~sh
python -B -S -m tools.gradcheck.repeated
~~~

### Replaying the trained selectors

The [optimizer replay](partner_fit.py) reconstructs the sampled circuits, hidden rows, independent Gumbel draws, two moving baselines, four control rules and updates. It uses the [earlier Python implementation](../check_contexts.py) of the public features and network. Both experiments use the same PyTorch Adam implementation, activation bank and circuit library. For exact recovery on CPU the entropy expression must be created before accumulating the sampled log probabilities. Reversing this order can change floating-point addition during backpropagation.

```sh
python -B -m tools.gradcheck.partner_fit work/new-partner-refits
python -B -m tools.gradcheck.verify_partners work/new-partner-refits
```

The first command checks all recorded training decisions, rewards, first gradients after clipping, logged learning curves and final tensors. It tests the averaging identity on **pre-clipping** gradients over all four relabelings of the first batch for each seed. Trusted local receipts permit interruption between fits. The [transfer check](verify_partners.py) verifies the controls against the original evaluation, regenerates classical and random choices, and checks the action at each public state against the fitted policy. It uses the study's batching order because different floating-point evaluation batches can break near ties differently.

To check transfer from the supplied checkpoints without repeating optimization, run `python -B -m tools.gradcheck.verify_partners`. This reports `full_training_replay` as false.

The estimator comparison uses the same 12 seeds and 320 optical systems across treatments and measurement budgets. It averages over arms, all 16 hidden rows and budgets before resampling seeds and systems. It also checks the separate stress sets of 128 circuits and 80 optical systems. All intervals are pointwise descriptions of this exploratory trial, conditional on the training library. The transfer experiment does not identify an effect of gradient variance alone.

The [partner trial receipt](evidence/partners.json) covers **all 48 refits**. They reproduced the first clipped gradients, all training actions and rewards, every recorded window of learning metrics and the final tensors exactly. Together they ran 18,432 updates and 1,769,472 training episodes. For the averaging check, the maximum residual norm divided by the larger of 1 and the target gradient norm was below 1.21 × 10⁻⁶.

The independent transfer pass verified 714,643 learned decisions and 1,682,432 evaluation episodes including references. The three summary tables matched across all 55 policy summaries, 310 replicate rows and 120 contrasts. The four optical certificate rates were 70.50% for conventional training, 70.05% for reciprocal pairing, 70.47% for the cycle and 70.13% for averaging. The focal cycle minus reciprocal contrast was **+0.42 percentage points** [−0.57, +1.46]. Five of the twelve seed differences favored the cycle. All six pooled optical certification intervals include zero. These intervals allow differences in either direction.

## Negative controls

[The probes](probes.py) mutate copies in memory. [All nine checks](evidence/probes.json) rejected the changed inputs. Valid-looking changes include replacing an initialization with a different seed's panel, reordering pilot batches or hash records, and swapping a block of control moments. They can pass local shape and feasibility checks. Independent replay catches those changes. The remaining probes test impossible ordered success counts, row relabeling, altered observations, missing histories and an incorrect action.

The transfer check also substitutes another rule's first gradient, swaps legal realizations of the same episode between the independent noise draws, and presents a different policy's valid evaluation paths to the checkpoint checker.
