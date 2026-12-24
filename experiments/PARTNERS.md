# Training with the same marginal gradient law

This exploratory study was specified after the main experiments, after the four-setting mechanism check, and before any runs of this training design. It is a test of what controls can and cannot predict optimization. It uses the main training pool, architecture and primary optical benchmark again. The latter has already informed research decisions. No new confirmatory comparison is claimed.

## Intervention

For each circuit draw, repeat the *same* two refined settings twice, with the same truth and four independent sets of action noises. Keep the order L1, R1, L2, R2. At fixed parameters the two draws within each setting are exchangeable conditional on the circuit and truth. Compare the following assignments for the control variate in each of these four episodes. Each row starts from the actor's own centered return.

| Method | Return to subtract, multiplied by 1/2 |
|---|---|
| Conventional | Zero |
| Reciprocal | The centered return at index [1,0,3,2] |
| Cycle | The centered return at index [1,2,3,0] |
| Average | The mean of both centered returns on the opposite setting |

Subscripts denote distinct realizations and never enter a policy input. The first two nonzero rules induce the same distribution for every individual contribution to a gradient at fixed weights and past training state. This follows from conditional exchangeability and independence of action noise. They can have different covariance across episodes, hence different distributions of the whole update. After the first update the parameters and moving baselines can differ.

Averaging is the usual symmetrization principle. For either choice of one opposite return per episode, exchange the two left draws, exchange the two right draws or do both. Averaging the resulting gradients over these four relabelings yields the average rule. Conditional on the circuit, truth and unordered pair of trajectories per side, this is the conditional expectation of either gradient. Its covariance cannot exceed either single-partner covariance in positive-semidefinite order before clipping and Adam. Neither an ordering relative to conventional training nor better transfer follows. This argument concerns stochastic gradients including the same per-episode entropy term and a fixed scalar baseline independent of current draws.

## Optimization and reproducibility

Use the 1,536 matched circuit systems, all twelve numerical seeds, the pretrained scalar bank and final checkpoint rule in [the original protocol](PROTOCOL.md). At each step draw 24 systems with replacement, with one row per draw. Use the same system draws, row draws, Gumbel noise, policy forward passes, centered-return arithmetic and optimizer schedule in all four conditions. Use a fresh common NumPy generator at seed 68000000 plus optimization seed. Use the same initial actor for all conditions at a given seed, learning rate 0.005, local entropy bonus 0.005, alternating three- and four-measurement budgets, Adam, gradient norm cap one and 384 steps. Update the two moving baselines separately with the same rule as before. This supplies 96 episodes per step and 36,864 per run. Only half as many independent systems enter each batch as in the main study. Comparisons must be made within this trial.

Check the first gradient and a training window, exposure to the sampled columns, truths and action noise, the full issued trajectories, trained checkpoints and reference choices. Test the averaging identity on actual gradients. If resources permit, independently replay more of the fitting process.

## Endpoints

For each final checkpoint, evaluate the two refined arms of all 320 original optical systems at both budgets, with all hidden rows, using the main evaluation batching and an exact reader. Retain raw paths and masks. Also evaluate the original disjoint-root stress sets at their declared budgets. Include the classical references. The focal comparison is **cycle minus reciprocal** in optical certification averaged across arms and budgets. Report average minus each of the two one-partner treatments, and all three control variates versus conventional RL. Also report test usage, root margin and realized score relative to the common-opening ceiling. Compute pointwise descriptive 95% percentile intervals from 10,000 paired bootstrap samples over optimization seeds and whole systems, retaining all within-system and same-seed comparisons. Use analysis seed 81281. Publish per-seed differences and all outcomes. The study is conditional on one training library. Do not claim a causal effect of realized variance in isolation. The shape of the minibatch distribution can change in many respects.
