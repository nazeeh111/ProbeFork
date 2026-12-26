# Can a learned score change the opening when every reading law agrees?

This is a follow-up to the [unknown-setting study](../unknown/PROTOCOL.md). Its sample rule and generator were fixed separately in [DATA.md](DATA.md) before drawing the study cohorts. The apparatuses and exact challenges were then generated, and construction checks began. This local analysis plan follows training-only development and precedes all final fits and transfer scores. This is not an external registration. Keep every seed, negative result and deviation.

## Scope

An agent has both response matrices of **one** arrangement, with specimen rows aligned. It can simulate outcomes but never observes the sampled setting. In each episode one of the sixteen names and one of two settings are independently uniform and both persist for up to three binary purchases. Success requires an identity supported in every world consistent with the record. An exact interpreter checks the evidence. The experiment concerns selection, with the hypothesis generator, predictions and report supplied.

Two arrangements share their entire response distributions within each setting. The intervention changes which names receive those responses. We deliberately selected pairs with disjoint sets of optimal openings. The [catalog specification](cohorts.json) contains 512 circuit training instruments, 320 primary transfer apertures and four secondary groups of 128, with two arrangements each. Rewiring and adders change the digital fault family or layout. Phase and homometric masks change the optical mechanism or structure. Report each group separately. All use the same action count, hypothesis count and budget.

For each instrument let $Q_i(j)$ be the number of worlds in which a name can be proved on arrangement $i$ after committing to test $j$ and then acting optimally. The ceiling for a common first move is
$$
 B=\max_j (Q_A(j)+Q_B(j))/64 .
$$
This allows an informed optimal continuation from the second step. The primary endpoint is public specimen identification, including failures, averaged over 64 worlds per instrument. The paired first test is a diagnostic. Models receive no pair identifier or screen statistics. Beating $B$ requires different openings on at least some pairs. It does not require inferring an undisclosed setting.

## Development

All pilot outputs are separate from the estimands. The pilots used only earlier training circuits and the newly generated training circuits. Two seeds (178 and 199) tried a shared 13-input, 16-hidden-unit evaluator at one, two and three simulated steps, with and without weighting final cells by mass at full depth. Scalar pilots tried gains 4 and 8 on seeds 178, 199 and 203. Under default initialization several fits became trapped at poor solutions. Reducing all three initial weights by a factor of 20 at gain 4 improved the training-circuit checks. This motivates the primary initialization. Retain the original scale as an ablation. The sampling pilot also produced high accuracy with signs that failed a universal certificate. We report both diagnostics. No pilot supplies a checkpoint or an independent test of the method.

## Policy

The planner can evaluate a future observation without making a measurement on the sampled device. For a possible cell let $s$ be its number of worlds, and $r$ the number of names present on both settings, computed by intersecting their surviving rows. For a nonempty cell, predict a utility per world
$$
 u(s,r)=3\tanh\{4(a/s+2br/s+c)\}.
$$
The three scalars are fitted. Evaluate a proposed purchase by summing $s u(s,r)$ over its two children. Empty cells contribute zero. For additional simulated depth replace a child's value by its best further action score if any further test splits it. Repeat up to the smaller of the specified depth and remaining budget. Gradients pass through these maximizations, shared equally at a tie. There are no fitted action labels or bootstrapped training targets. Planning uses a known model and exhaustive lookahead. Both $s-r$ and the exact identification rule can also be computed without learning. The classical solution is an essential control.

Choose among all tests that split the surviving worlds. Stop only at the budget or when none splits. A valid early identification may therefore cost more than necessary. These restrictions apply to the learned policy. Use a softmax of the action scores during fitting and greedy choices for deployment. Recompute scores after each purchase.

## Fit conditions

Use seeds 26001 through 26024. For each scalar head reset the CPU PyTorch seed, initialize a single float64 `Linear(2,1)` in the default order with bias and multiply all weights and bias by 0.05 except where specified. Every condition has its own optimizer. Use one CPU thread. Run 384 updates of 32 presented arrangements each, clip gradient norm to one, and use Adam with learning rate 0.005, moments 0.9 and 0.999, epsilon $10^{-8}$, no weight decay, no entropy bonus, and `foreach=False`. Retain only final parameters for transfer. No selection among seeds. Keep per-update rewards, losses, norms, first and last clipped gradients and sampled actions.

The first eight conditions use the [earlier uncalibrated circuit training set](../../results/unknown/data/train.jsonl.gz), with 1,024 systems and no placement-conflict screen. A presentation here is one entire two-setting system. Except for Sample, integrate the expected terminal reward over every legal action history and all 32 worlds under the current stochastic policy and differentiate its negative mean.

| Name | Change from Plan |
| --- | --- |
| `plan` | Full three-step lookahead, public identification reward |
| `near` | Look only one purchase ahead |
| `next` | Look at most two purchases ahead |
| `masked` | Replace the intersection count in every prediction by its mean under independent row relabeling, $n_0n_1/16$, for live side counts $n_0,n_1$. Retain the actual public reward. |
| `assisted` | Reward identification after the reader learns the setting at submission. No change to the controller's observations. |
| `default` | Keep the initial weights and bias at the PyTorch default scale |
| `net` | Replace the scalar utility by the first head of the preceding [13-feature learner](../unknown/PROTOCOL.md), 240 weights with tanh hidden units. Evaluate that same head on every depth, with mass weighting and no extra multiplier or outer tanh. |
| `sample` | Sampled REINFORCE with public reward |

Four additional conditions use the 512 training pairs. `together` and `apart` integrate the reward exactly. `together_rl` and `apart_rl` use sampled REINFORCE. These conditions share Plan's scalar head, initialization and three-step search. They isolate whether presentations of both arrangements from the same drawn instrument occur together within a batch. All four see identical draws up to ordering within consecutive two-update blocks. Comparing to the 1,024 earlier systems instead changes selection and diversity as well as the pairing. No isolated causal claim about matched versus ordinary data follows from that comparison.

## Randomness and exposure

Use NumPy `default_rng(26000000+seed)`. Generate integer arrays of shape (384,32) for indices in $[0,1024)$, then specimens in $[0,16)$, followed by Gumbel noise of shape (384,32,2,3,7). Use all indices in the natural training conditions. For Apart, in each consecutive two-step block keep the first index row, mapping $2i+j$ to instrument $i$ and arrangement $j$. On the next step toggle its low bit for the same 32 instruments. Keep specimen draws and noise attached to their original positions. For Together interleave the two rows in column order, also interleaving their names and noise, then cut back into two rows of 32. Keep unused draws for alignment.

For every sampled presentation use both settings of the same uniform name, with independent Gumbel noise per action, depth and setting. Sample by maximizing logit plus noise. Multiply each trajectory's summed log probability by its own terminal reward minus the running mean before the update. Minimize the negative batch average. Start the mean at 0.5, then use 95% previous mean and 5% new average reward. Each sampled fit uses 24,576 episodes. Integrated and sampled learning have different exposures even when update counts agree. Report CPU and actual purchases.

## Deployment and checks

Do not score a learned policy on the transfer populations until all fits are complete. Evaluate every final fit, scalar and network initializations, and the previous 24 trained `specimen` controllers with their original 720 parameters. Use the same tie priority per instrument across arrangements, worlds, decisions and methods. Draw one permutation of seven indices per instrument from `default_rng(260091)`, continuing in cohort and file order after training. Round legal learned scores to the nearest millionth, ties to even. Retain all maximizing actions, deployed trees, actual survivor sets and charges. Check both the best and worst counts under free choice among the new greedy ties. Report purchases over all trials, openings that change across the pair, both openings optimal, results after optimal continuation, and the effect of the setting-dependent test.

Include the exact adaptive public optimum and best common opening, an ordinary-only optimum, the best fixed batch, entropy, an edge-cut rule, entropy rollout, split and replan, and a full planner maximizing the accuracy of a best single guess. Include a simple full-lookahead hand score with $(a,b,c)=(3,1,-2)$, using the same smooth utility. Its sign is known analytically. Also compare a shortcut that uses the locations of names potentially identifiable after every test. Do not attribute the benefit of exact model search or of supplied information to learning alone.

For the unmasked three-parameter models inspect the **sign** of the fitted head separately from the deployed scores. Use the exact represented float64 parameters converted to integer ratios. A positive answer predicts public identification. Evaluate the four decisive cells for a cap of two compatible settings per name and compute the largest certified cap. Check the applicability of the claim with counterexamples and larger menus. A certified sign can be used as a binary terminal value for exact planning. The sign test does not certify the smooth controller, fitting procedure, simulator or held-out rate.

## Inference

On the 320 new apertures the five primary differences are

1. Plan minus the common-opening ceiling.
2. Sample minus the common-opening ceiling.
3. Together minus Plan.
4. Together minus Apart.
5. Together RL minus Apart RL.

Use the deployment outcome above. Each training seed and each instrument have equal weight. Resample entire paired seeds and instruments independently with replacement, preserving method alignment and both arrangements, using the same indices for all methods. For 20,000 draws from `default_rng(260092)` generate all seed indices as one int64 matrix, then all instrument indices in a second matrix. Use two-sided 99% percentile intervals with linear interpolation (Bonferroni family of five). Declare a positive result only if the lower limit is positive. Report zero-width intervals at zero as observed ties, without claiming equivalence. All other comparisons are descriptive. Use 95% intervals on the same draws for selected comparisons, continuing the random stream in cohort order with fresh draws for each secondary population. The fixed priority draw and training pools are conditioned on. Independently verify physical matching, powers, input equivalences, training, held-out decisions, cost and inference. These are internal checks of deterministic experiments.
