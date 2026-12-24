# Can extra feedback prevent a preference for inconclusive evidence?

This is a follow-up to the [joint reporting study](../../tools/joint/PROTOCOL.md). The main transfer results, the joint-actor interventions, its incentive diagnostic and the other exploratory findings motivated this design. We have seen the original training libraries, validation and test results. We have not yet generated the two evaluation cohorts specified here, or optimized the proposed changes. This local protocol is fixed before those runs. It has no external registration.

## Question

The verifier can tell that an experiment provided conclusive evidence even if the learned agent failed to submit it. Does assigning that information to the measurement choices improve the fraction of conclusive records? Does the increase reach **valid reports**? The original signed-reward agent may avoid expensive reporting mistakes by leaving evidence unresolved. A better record does not ensure a better answer.

The new signal requires the exact comparison of survivors against the complete public menu. It uses no additional purchases, truth labels, policy search, solution sets as training targets or intermediate rewards. It **does** supply an extra terminal bit of supervision. A favorable contrast cannot demonstrate the same learning from the signed score alone.

## Intervention

Use the joint study's 22-parameter policy. Train both of its pre-existing verdict parameterizations, the original coordinates and the invertible [basis](../../tools/joint/BASIS.md), with the same zero initialization, count sharing, number of updates, Adam settings, clipping, float64 CPU implementation, data, draws and final-checkpoint rule. The basis encodes helpful boundaries. It was developed after observing the original study. No further search over architectures or learning rates.

One terminal report gives $R=1$ for a valid identification or tie, $0$ for a valid unresolved report and $-1$ otherwise. Put $A=1$ if the observations suffice to certify an entire clean class, otherwise zero. Compute $A$ from a replay after submission. Let $A'$ be that bit for the matched counterpart, facing the same latent row with independent action noise in the same batch. Detach all signals. Use the following multipliers on the summed log probabilities, with $n=16$ during training.

| Treatment | Measurement choices | Report | Purpose |
|---|---|---|---|
| signed | $R+1$ | $R+1$ | Exact original control |
| priority | $A+(R+1)/(2n)$ | $R+1$ | Give evidence priority with signed tie breaking |
| peer | $A'+(R+1)/(2n)$ | $R+1$ | Same batch of evidence bits assigned to the other arm |
| paired | $A-A'+(R+1)/(2n)$ | $R+1$ | Use counterpart as a baseline |
| evidence | $A$ | $R+1$ | Measure the role of the signed term |

The priority objective for an individual experiment is $R+2n(A-1)$. Changing the offset has no effect on the expected score gradient. The reporter uses its own action-independent baseline, and the selector's gradient is divided by $2n$. Keep global norm clipping and Adam unchanged. These operations can change the effect of noise. Only the **unclipped expectations** of paired and priority agree, conditional on fixed weights and a fixed system/truth. The peer assignment tests whether the extra bit has to refer to the agent's own actions. It can also change variance. At deployment the agent receives no feedback from the other arm. Report only the original public rewards and actual verified responses.

## Samples and controls

Train on all 1,536 original matched circuit families, with the twelve original optimization seeds and draws. Each of ten conditions gets 384 steps of 48 pairs with three or four purchases alternating. Require the 24 signed controls to match the previous optimization archives at each saved checkpoint and on every training purchase, response, proposal, claim and reward. Require matching system, row and random draws across treatments. Record every trajectory for new conditions and retain the control reruns. No pilot scores enter the estimates.

Generate fresh positive-mask diffraction systems (`fresh`, 320 families) and a separate homometric structural test (`homometric`, 128), in this order, per [the fixed specification](panels.json). Apply the main cohort generator with no conditioning on a solved value. Exclude all system and Hamming-distance fingerprints present in the sixteen earlier standard cohorts, four context and two challenge cohorts, and earlier generated families in this study. Screen all four arms of each family. Independently reconstruct optical predictions, check pairing, and verify that the trained policy never sees these panels during fitting.

Evaluate each final deterministic policy on both refined menus, both budgets and every possible true row. Check all reports on the actual observations. In addition compute the exact fixed, entropy-greedy and exact adaptive counts with an ideal reader on those panels. Use smallest test index to break entropy ties. These classical references compare evidence availability. Our agent must also report correctly. Evaluate the starting policy as a diagnostic. Use the same [numerical deployment convention](../../tools/joint/DEPLOYMENT.md) throughout.

## Analysis

The two focal estimates on `fresh` are **priority minus signed** in available resolution $A$ and verified certification $[R=1]$. Average equally over the two parameterizations, keeping them paired for every seed and system. Average arms, budgets and all truths within systems. Use 10,000 draws of the previously specified two-way crossed bootstrap at seed 81281, with optimization seeds and test systems separately resampled. Use percentile intervals at 97.5% for those two estimates (Bonferroni for two comparisons). This is a planned comparison on new panels within a larger exploratory investigation. It does not correct for the development history or for stopping and selection across the project. The original training library and generator are fixed.

Report separate effects by parameterization, the structural test, priority minus peer, paired minus priority, and priority minus evidence. Use descriptive pointwise 95% crossed intervals for these diagnostics. Include seed-level values, unsupported claims, signed return, exact set accuracy, identification and proven ambiguity. Check the reporting inequalities of the earlier study for all final policies. Avoid treating separate episodes or parameterizations as independent replicates. A claim about resolving the incentive at an exact optimum requires a proof, and does not imply that training reaches that optimum.

