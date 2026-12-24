# Can both instruments certify the same hidden case?

## Timing and motivation

This exploratory study follows the primary selector, curriculum, partner-assignment, retention and evidence-credit results. A finite search found an eight-row example where unlimited single-instrument data do not determine which policy can protect the same physical case on both instruments. The example uses exchanges within old classes that the general generator excludes. It informs the research question but is outside these evaluation populations. This plan precedes the new fits and generation of the new optical panels. It is a local specification. No external registration or priority guarantee is claimed.

## Endpoint

Use exactly one arm at deployment. A controller knows the candidate predictions for its instrument, receives only the readings it purchases, and has no access to the other menu, a trained counterpart, the row label or a shared trajectory. Deploy the same deterministic controller once on each arm with the same hidden case. The principal outcome is the probability that **both** transcripts permit valid certificates for that case, for an exact reader. Neither run can use the other's measurements. Each has its own hard budget. The refined partitions are equal by construction.

This changes the main study objective. With an exact reader let $R_L,R_R$ be binary certification indicators. Joint evaluation uses $R_L R_R$ instead of their average. Also show the average, either-arm rate, measurements, split into unique and ambiguous joint successes, and the result expected from a uniformly permuted correspondence of truths within each system. A change in joint success can come from better individual measurements, a change in which cases are resolved in common, or both.

## Four matched fits per seed

Use the main 1,536 circuit families, pretrained numerical selector, twelve seeds and final checkpoint rule. At each of 384 updates draw **three** circuit families uniformly with replacement. On each family run both arms for each of its sixteen hidden rows, giving 96 episodes. Sample actions with fresh independent Gumbel noise, using the same stream across treatments. First draw the family indices, then the entire horizon of action noise, then one independent uniform permutation per family. Use NumPy default_rng seeded with 74,000,000 plus the optimization seed. Alternate budgets three and four beginning with three. This is a different exposure distribution from the original 48 pairs of single-row draws. Comparisons are within this experiment.

Compute all four detached return vectors in all four treatments from the same form of minibatch. For the loss use the vector specified below, a moving scalar baseline for each horizon initially 0.5 with update coefficient 0.05, local entropy coefficient 0.005, Adam learning rate 0.005 and global norm cap 1. Score the same number of tests and use the same padded tensor shapes in every condition. Actual readings can differ. Retain the final parameters for every seed.

| Condition | Credit for the episode at row i |
|---|---|
| Own | Its own return |
| Aligned | Its own return times the opposite arm's return on row i |
| Shuffled | Its own return times the opposite return selected by the permutation, using the inverse on the other arm |
| Averaged | Its own return times the mean of the sixteen opposite returns |

At fixed trajectories the shuffled and aligned controls change only the assignment of existing returns. A random permutation can have fixed points. The averaged control integrates over the permutation exactly, conditional on the sampled actions. Its expectation corresponds to the product of two individual success probabilities with independent truths. The acquisition score terms in the three product treatments use the same normalization. Before clipping, excluding the common entropy term, their expectations are one half of the gradient of their respective product objectives. No optimal action, continuation value or reference success set enters training. Numerical layout follows the main deployment implementation.

## Evaluation and uncertainty

Generate two fresh optical sets in [this order](panels.json), excluding system and whole-table fingerprints from all 24 previous main, context, challenge and credit populations, and previously generated members of this study. Cover every truth on both arms and at both budgets. Include matched untrained weights, greedy entropy, equivalence-class methods, entropy rollout, fixed design and exact marginal planning. Report separately the joint optimum over two trees when the correspondence and both menus are given to the planner. Enumerate the attainable success sets with pruning under set inclusion. Show the best intersection among marginally optimal pairs as a second reference. These are centralized upper bounds for the decentralized policy.

The two planned contrasts are **aligned minus shuffled** and **aligned minus own** in joint certification on the 320 positive-mask systems. Average both budgets and all truths within a system. Draw 10,000 paired bootstrap samples with the 12 training seeds and the complete test systems as crossed axes, seed 81281. Use two-sided 97.5% percentile intervals for these two comparisons. Report 95% pointwise intervals for the averaged control, additional endpoints and the separate structural check on 128 signed phase plates. The analysis is conditional on one training library. The experiment cannot identify a mechanism of improvement from an observed gain alone.

## Integrity

Retain every issued action, reward, sampled system, row correspondence, realized exposure digests, update windows, initial gradient and final tensors. Reconstruct test predictions independently, require identical pre-update draws and exposure between methods, verify every recorded history without access to the optimizing code, and compare against a second implementation of training. Preserve failures and any corrections to the protocol. The studies and their code reviews are internal.

