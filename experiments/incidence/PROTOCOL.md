# What does an individual candidate contribute to a measurement score?

## Motivation and scope

The circuit-to-diffraction study supplied 34 features, including summaries of the two branches. This follow-up gives a small network the binary prediction matrix, a live-row mask and the remaining budget. It asks whether training still helps and whether preserving variation between individual candidate rows adds anything beyond pair counts. The network builds set intersections and takes moments. These are designed invariances. It does not read schematics, invent hypotheses or learn to eliminate candidates. No pretrained parameters enter this study.

This is a local design fixed before the new fits and collection of the evaluation sample. The primary study and earlier secondary analyses motivated it. It reuses the training population. It is separate from the 64-seed size-transfer study. No pooling, replacement seeds or selection by outcome. The implementation check using seed 408 and the first public training pairs is excluded. All inference for the new test cohorts takes place after fitting.

## Information and controls

At every step treat each possible test outcome as a set of live rows. For set $u$ and each row $r$ in it, look up a learned 12-dimensional vector for $|u\cap v|$ for every outcome $v$ containing $r$. Take the average across tests. Across rows in $u$ give the network the mean and the coordinatewise second raw moment of this vector. Concatenate the fractions of the original 16 rows in this outcome and still live overall, and the remaining budget divided by four. Apply a shared 32-unit SiLU layer per outcome. Add the embeddings of the two outcomes and score via a 16-unit SiLU layer and a linear readout. Only tests that split the survivors are available. No class counts, optimal actions, geometry, truth or partner identity enter a measurement score.

Use the same [architecture](policy.py) and parameter count for the three fitted conditions. Compute both moment tensors before selection, retaining matrix shapes even for the ablation.

- **Paired** uses both moments and a partner baseline.
- **Own** uses both moments and conventional reinforcement learning.
- **Pooled** uses the partner baseline and squares the mean message in place of the second moment. Its scores depend only on the current one- and two-test counts, so the initial scores must agree across paired instruments. After taking a measurement these conditional counts can differ.

The initial control is the full policy before training, from the same initialization as Paired and Own. Pooled changes the function at initialization as well as later gradients. Paired minus Pooled compares these two complete training and deployment procedures. A difference need not be mediated exclusively by the opening.

## Fitting

Use every pair in [the original circuit population](../../results/datasets/matched.jsonl.gz) with its published ordering. Use 16 seeds, 18101 through 18116, common to all conditions. For each seed initialize the model with that seed. Use the same [schedule](../train.py) and random numbers in all three fits. Call `schedule(seed, 16, pairs, 48, 384, (3,4))` with 48 systems sampled with replacement per update, two arms with a common uniform truth, and independent Gumbel noise for each action. This is 384 Adam updates and 36,864 episodes per fit. Pad action calls to the full budget, scoring inactive positions as zero in the gradient. Count actual purchases. All training uses deterministic CPU PyTorch in float32 with one thread.

The terminal reward is one if every survivor has the same complete word and zero otherwise. Use the sum of sampled action log probabilities multiplied by the centered undiscounted return, plus a 0.005 bonus on the sum of conditional action entropies. Maximize this batch mean. Center at the pre-update baseline, initialized at 0.5 separately for each budget and updated with decay 0.95 from each batch. For the two paired conditions additionally subtract half the partner's centered return. Clip the parameter gradient to Euclidean norm one. Use Adam at 0.005 with default betas and epsilon. Use the final checkpoint of every fit.

## Evaluation

Use [the cohort specifications](cohorts.json) in file order with [the original generation and exclusion rule](../catalog.py). Exclude systems and distance signatures from all 16 primary catalogs and the three previous handoff catalogs, and from earlier new cohorts. The primary population is 320 new positive-aperture systems. The 160 phase and 160 adder systems test new optical mechanisms and circuit structures descriptively. Each has 16 equiprobable truths, two instrument configurations and budgets three and four. The fixed evaluation priority for ties is a separate uniform permutation for each system in file order, shared by arms, policies and budgets, drawn by `np.random.default_rng(1994000).permutation(7)` from one continuing stream.

Deploy by argmax using the learned weights and float32 normalized moment inputs promoted to float64. Round legal logits to the nearest millionth, ties to even, before the common tie rule. Also evaluate row entropy, class entropy, entropy rollout, the best fixed batch and exact adaptive planning on these same menus. All methods have the same exact reader. Integrate over every truth on both arms and both budgets. Report final certification, singleton identification, certified ambiguity, number of tests, the opening with optimal continuation, and the frequency of switching openings across arms.

## Planned comparisons and evidence

The only primary endpoint is final certification on the positive apertures. Compare Paired minus initialization, Paired minus Own and Paired minus Pooled. Average equally over systems and optimization seeds after averaging budgets, arms and truths within each system. Use a crossed percentile bootstrap resampling seeds and systems independently with replacement and taking their Cartesian product. Use the [existing bootstrap](../stats.py), 30,000 shared draws, generator seed 973151, and two-sided intervals at level $1-0.05/3$ (linear quantiles). Report every seed difference. Intervals condition on the common training pool. Treat a comparison as positive evidence only when its interval is wholly positive. Lack of a detectable difference does not show equivalence.

Save all checkpoints, training actions, rewards, multipliers, first gradients, schedule digests, timing, deployment traces, root scores and system contributions. Replay truths against the physical data and check that policies are nonanticipating. Verify order and polarity symmetries and the equality of Pooled openings by arm. Independently check the moment calculation, score records and uncertainty estimates. Keep failures and unfavorable results.

