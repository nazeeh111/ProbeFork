# Does practicing different opening moves help?

In the main optical test, a single first measurement was optimal on both menus in 637 of 640 apparatus–budget combinations. A learner could do well there without responding to the changed detector. The [first stress tests](../results/tables/pairs.csv) showed that on harder examples the direct selector often failed. We tried making the difficult choice unavoidable on **every training pair**.

## The result

On 256 fresh optical systems selected to require different first purchases, training only on disjoint optimal starts **reduced** the opening margin in all twelve seed averages. Both groups fell short of what a policy restricted to a shared opening could attain with exact planning.

| Endpoint | Disjoint in training | Shared in training | Difference and pointwise 95% interval |
|---|---:|---:|---:|
| Opening margin | −2.60 pp | −2.04 pp | −0.56 [−0.86, −0.29] pp |
| Changed opening | 14.01% | 14.16% | −0.15 [−2.69, 2.52] pp |
| Both openings optimal | 2.12% | 2.39% | −0.28 [−1.12, 0.57] pp |
| Certified at termination | 63.61% | 64.61% | −1.00 [−1.32, −0.68] pp |
| Measurements | 3.376 | 3.380 | −0.004 [−0.007, −0.001] |

Differences use unrounded observations. A percentage point is abbreviated pp. [All contrasts](../results/contexts/tables/contrasts.csv) · [Individual runs](../results/contexts/tables/seedwise.csv) · [Opening comparisons](../results/contexts/tables/pairs.csv) · [All methods](../results/contexts/tables/policies.csv)

For each menu let $Q_j$ be the number of the 16 rows that an exact planner can certify after starting with test $j$. If the learned policy picks $a,b$ on the two menus, its opening margin is

$$
M=\frac{Q^A_a + Q^B_b - \max_j (Q^A_j + Q^B_j)}{32}.
$$

This grants the policy optimal continuation after its own opening. It isolates the first decision. Actual certification uses the deployed policy all the way through the episode. The measured difference in final performance was negative for every seed as well.

## What changed

Take a circuit, sixteen fault hypotheses and two configurations of an internal tap. Construct six ordinary output readings, then change **one** ordinary stimulus, allowing an output inversion. This yields two contexts. In each context the two tap settings form one pair. They have matching one- and two-test distributions, including the specified matching within class-size strata. The question is whether their count-optimal first actions have anything in common. Ties count, irrespective of the measurement cost tiebreak.

- In the disjoint context (`split`), an optimal policy has to choose different openings.
- In the shared context (`shared`), there is at least one common optimum.
- Between contexts, keep every fault, tap and control, presentation order, ordinary test balance, all four partitions of the candidates and each refined menu's maximum attainable count.

The [generator](../experiments/contexts.py) uses the first disjoint candidate with at least one nominal match. It chooses a matched substitution uniformly, then rejects the bank if it duplicates the control up to complement. A [rejected example](../results/contexts/diagnostics/rejected-51003290.json) exposed the need for that last check. The [correction record](../results/contexts/diagnostics/correction.json) includes the digest of the 268 earlier valid draws. An [independent replay](../results/contexts/replay.json) covered all 48 optimizer runs, 3,522,560 evaluation trajectories and 600 contrasts. The [checker](../tools/check_contexts.py) replays circuit inputs, physical predictions, matching, orientation and oracle values. It detects even a substitution with the right outcome counts but wrong canonical polarity.

This comparison estimates a change of **training population**. At least one two-test joint count also changed between contexts on 1,023 of 1,024 training chips and all 192 test chips. The best score with no new tap, the control value and other decision features can change. These [observed differences](../results/contexts/check-independent.json) prevent assigning the effect specifically to disjointness. They do not violate the within-context matching contract.

## How it was measured

For each budget we drew 512 training chips and 96 more for testing. Crossing two training populations with conventional and paired return baselines gives four conditions. All 48 runs used the same 384-step numerical training prescription as in the main study. Within an optimization seed we fixed system indices, fault choices, action noise and shuffle draws. The [training records](../results/contexts/weights/) include digests of the actual column stream as well as the random index schedule. An oracle selects the populations. The deployed policy sees no proposed replacement, counterpart trajectory, oracle value or preferred action.

Two new groups of 128 diffraction systems each used three and four measurements respectively. They have eight available tests, versus seven in training. We also checked the two held-out circuit populations and revisited the original optical sample. Read the [plan](../experiments/CONTEXTS.md), [screening counts](../results/contexts/check.json) and [measurement paths](../results/contexts/paths/).

The focal estimate averages the two return baselines. We resampled whole seeds and whole systems 10,000 times, reusing seed draws across budgets but resampling the two optical groups separately. This retains comparisons among policies, arms and true cases. The intervals condition on the particular training libraries and screening rules. The design followed the original findings and was fixed before these training runs. See [how to regenerate and check these results](reproduce.md#change-the-training-distribution).
