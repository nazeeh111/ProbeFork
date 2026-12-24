# Follow-up on the distinction between unique and ambiguous evidence

This **exploratory intervention** follows inspection of the initial comparisons. It is separate from both the primary analysis and the [joint training protocol](PROTOCOL.md). In the first eleven completed count checkpoints (through seed 239), eight reporters passed a sufficient test for recognizing singletons while failing every ambiguous class. Two passed the universal test for every report. One failed the singleton test. Partial sensitivity runs and initial deployment results were also available. The original test data have been used in earlier work. This is a targeted follow-up on the same populations.

## Hypothesis

The affine logits for identification and ambiguity share an inverse-size input $u=1/\max(1,s)$. Their intercept and slope can receive gradients favoring the same class on both singletons and plural records. There is also an unresolved logit for each test, with the same intercept and slope across tests and a shared coefficient multiplying the test's minority count $z$. An update favoring one separator can favor invalid unresolved claims on other records. Can a **fixed invertible change of optimization coordinates** help an agent learn the entire rule?

Use exactly the count architecture. At every model call retain the original inference code, including the same logit functions. Optimize the last seven coefficients in coordinates $(a',b',c',d',e',f',g')$ such that the deployed coefficients are

$$
a=a'-3b',\ b=4b',\quad
c=c'-3d',\ d=4d',\quad
e=e'-3f'-4g',\ f=4f',\ g=8g'.
$$

Thus the optimized coordinates correspond to the input functions $4u-3$ and $4(2z-1)$ instead of $u,z$. The map is invertible. It preserves every representable stochastic and deterministic policy and the zero initial verdict logits. It changes gradient clipping and the effective Adam updates. No simulator, transcript, set logic or sample-specific computation enters the map.

This choice supplies **strong domain knowledge**. The first feature takes opposite signs at one and two candidates, the second at minority counts zero and one. Its magnitude of at least four matches or exceeds one plus the largest magnitude of the inverse-size feature. The coordinate system deliberately encodes useful decision boundaries. No sign of a learned weight or report is constrained. Success would show that the feedback can train this deliberately conditioned model. It could not establish that a learner discovered those boundaries without help.

## Fixed comparison

Use the same twelve seeds, 384 updates, 36,864 episodes per seed, optimizer, norm cap, zero report initialization, count sharing, fixed baseline, test and report draws, training exposure and final-checkpoint rule as count. Preserve all resulting actions and submissions. Require identical action, proposal and label histories through the batch of first acceptance in the two conditions. Evaluate all original circuit and optical cohorts with both budgets, both arms and every truth. Never change a checkpoint after examining results. A failed run is a result. No further basis or hyperparameter search will follow. There is no fitting pilot for this extension.

The principal diagnostic is the number of reporters passing the all-size affine validity test. Compare certification, signed reward, total available resolution, and unsupported claims against the original count agents on the held-out optics, with the same descriptive intervals. Report other cohorts, identification, ambiguity and validity separately. Verify training and scoring and use independent greedy replay as in the joint study. This experiment tests a complete optimization intervention, with no attribution to one coordinate or to centering alone. It does not establish that decision boundaries are hard to learn in other architectures.
