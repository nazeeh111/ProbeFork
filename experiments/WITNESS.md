# A proof check for a learned threshold rule

**Exploratory follow-up.** Early optical evaluation of the larger reader revealed many cases with correct membership and the wrong verdict. This motivates a much stronger inductive bias. It is easy to write an exact solution here. The purpose is to isolate a failure of statistical pooling and test a sufficient condition for a trained reader's correctness.

Keep the same 12 seeds, circuit training and validation pools, random subsets, inputs, supervision, optimizer, step count and calibration recipe as in [the reader study](READER.md). Use no additional labels. Replace the unordered neural aggregator with two affine functions of normalized Hamming distances, four free real parameters in total. For candidate i and pair i,j let

* $u_i=6(a-8b x_i)$, where $x_i$ is i's fraction of disagreements with readings, divided by menu width as in the reader input.
* $v_{ij}=6(8c y_{ij}-d)$, where $y_{ij}$ is the fraction of all tests distinguishing i and j.

The factors 6 and 8 set logit and input scales. Positive $u$ proposes a member. Define $M$ as the maximum of $\min(u_i,u_j)$ over distinct pairs and $D$ as the maximum of $\min(u_i,u_j,v_{ij})$. Use logits $(-M,\min(M,-D),D)$ in identified, ambiguous, unresolved order. Take the maximum over off-diagonal entries. At least two candidates are assumed. All four parameters are randomly initialized near zero without sign constraints.

**Checkable condition.** For a menu with $m>0$ probes, test all four strict inequalities $a>0, d>0, 8b>ma, 8c>md$. These are exact rational comparisons on exported weights. When they hold, $u$ is positive precisely on survivors and $v$ is positive precisely on pairs with distinct predictions. All normalized discrepancies are zero or at least $1/m$. Consequently $M>0$ exactly when more than one candidate remains, and $D>0$ exactly when some legal test separates two survivors. $D$ cannot be positive unless $M$ is positive. Assuming a nonempty surviving set, exactly one logit is positive, and it is the correct one. The first separator of the proposed set completes the witness for an unresolved verdict.

This certifies the rule interpreted over the rationals at every width satisfying the inequalities. It says nothing about omitted mechanisms, noisy evidence, nonuniform costs or a floating-point implementation's rounding behavior. Evaluate actual floating-point predictions independently on the archived traces. Retain every seed, including failures. Compare with the larger reader and the exact interpreter. Any gain bundles the highly specific logical structure and optimization. It cannot show that learning is needed, or that general language reasoning emerged.
