# What one gradient misses

A minibatch can become noisier even when every individual update looks just as good as before. The following experiment changes only the partner assigned to each episode. Run it without installing a training framework.

```sh
python -m probefork quartet 0 2 > quartet.json
python -m probefork compare quartet.json
python -B -S -m tools.check_quartet
```

Use `--device circuit` on the first command for a digital implementation. Add `--verilog` to the last for independent gate simulation with Icarus Verilog. The [archived check](../results/audit/quartet.json) exercised orders 2 through 4 on both devices. The source includes the [apparatus compiler](../probefork/quartet.py) and [independent variance calculations](../tools/gradcheck/).

## Four settings, two assignments

There are 16 equally likely causes and a budget of three tests. Bit `i` of a column gives the response of cause `i`. The ordinary columns are 43692, 13104, 50112 and 64512. At a final detector choose just one setting. In the optical version the four choices rotate a coherent reference at one fixed pixel without changing its power or the comparator threshold. In the circuit version they apply different stimuli to one parity checker.

| Setting | Last column | Counts attainable after each possible first purchase | Unique best opening |
|---|---:|---|---:|
| 0 | 8314 | 3, 4, 5, 4, 3 | 2 |
| 1 | 4282 | 3, 4, 5, 4, 3 | 2 |
| 2 | 1594 | 3, 4, 4, 5, 3 | 3 |
| 3 | 2362 | 3, 4, 4, 5, 3 | 3 |

All menus refine the same two doubletons. All 32 indexed batch profiles and every labeled pair law agree, and every two settings differ on four rows. The high bit of the setting tells which two tests to exchange (2 and 3). The low bit tells whether to complement test 0. Under this transformation the **sets** of full response words agree. No row is relabeled in the actual experiment. The policy can determine its setting from its own public predictions.

For every minibatch, draw one truth uniformly and sample four episodes independently conditional on that truth, one at each setting. Fix the actors and all four trajectories. Either match settings 0 with 2 and 1 with 3 (XOR 2), or match 0 with 3 and 1 with 2 (XOR 3). In both assignments every pair requires different optimal first tests. Under either assignment a common first test loses 1/32 in mean certification, even with ideal continuations. Column 63 provides a control with the same one-bit frequency as each alternative, preserving the original fourteen classes.

## Exact example

A stochastic policy chooses between two fixed depth-three trees. Its one trainable parameter is the log odds of selecting tree 1, evaluated at zero. The decision is fair. The two preorders for setting 0, zero branch first, are `[0,1,2,2,1,2,3]` and `[2,1,0,4,0,4,1]`. Apply the transformations above at other settings. Each tree earns 1 at a singleton and 0 otherwise. The public verifier supplies the exact report.

For episode $i$, let $U_i$ be the tree choice, $R_i$ the reward and $\pi(i)$ the assigned partner. With the fixed mean $b=5/32$, the contribution to the ascent direction is

$$
G_i=(U_i-1/2)\big[(R_i-b)-\alpha(R_{\pi(i)}-b)\big].
$$

At zero log odds the entropy derivative vanishes. On **every** ordered pair the entire law of $(U_i,R_i,R_{\pi(i)})$ is $(25,3,2,2,23,3,4,2)/64$ in binary lexicographic order. Every individual $G_i$ consequently has the same distribution under both assignments. Its variance falls from $536/16384$ to $515/16384$ under either pairing. Yet $\mathrm{Var}(\sum_i G_i/4)$ moves in opposite directions.

| Assignment | $\alpha$ | Expected average | Variance × 65,536 |
|---|---:|---:|---:|
| Conventional | 0 | 1/64 | 268 |
| XOR 2 | 1/2 | 1/64 | 183 |
| Directed four-cycle | 1/2 | 1/64 | 247 |
| XOR 3 | 1/2 | 1/64 | 311 |

The change comes from covariance. [The proof](../paper/pairing-proof.tex) decomposes the average into orthogonal terms. Verify the values directly using rational arithmetic.

```python
from fractions import Fraction
from probefork.quartet import distribution

for indices, alpha in [((2, 3, 0, 1), 0),
                       ((2, 3, 0, 1), Fraction(1, 2)),
                       ((3, 2, 1, 0), Fraction(1, 2))]:
    hist = distribution(indices, alpha)
    mean = sum(x * n for x, n in hist.items()) / hist.total()
    variance = sum((x - mean)**2 * n for x, n in hist.items()) / hist.total()
    print(mean, variance * 65536)
```

This example was selected retrospectively. Its continuations need not be optimal. A second variant, `optimal=True`, uses deterministic count-optimal continuations given either allowed root. It preserves the pair law of rewards, with variances 556, 575 and 511 in the same units for conventional, XOR 2 and XOR 3. Its individual gradient laws can differ. An [independently enumerated randomized variant](../tools/gradcheck/exact.py) combines both properties on the two disjoint assignments. The binary choice selects a root and then an independent draw chooses among optimal continuations. Its corresponding variances are 748, 751 and 735. Reading the auxiliary share coordinates first preserves the examples at every matched order. At higher order a physical share can itself be an optimal first test in all settings.

## Does this happen with the learned networks?

The [neural experiment](../experiments/QUARTET.md) integrates over all stochastic action histories of each initial, paired and conventional numerical network. It uses the original float32 features and weights promoted to double precision. A shared scalar baseline is each policy's own expected certification on the quartet. It includes all 28,033 trainable components and the local entropy term before clipping. The [44 logit input vectors](../results/quartet/geometry.npz) suffice for all 412 terminal histories of one setting. A permutation check at every reachable state allows reuse on the other three. Each [model archive](../results/quartet/) gives the logits and Gram matrix of parameter derivatives, sufficient to reconstruct all the inner products.

The percentages below are the mean across seeds of the proportional change in the covariance trace at $\alpha=1/2$. Positive values mean **more** variance. The cycle column averages the six directed cycles. XOR 2, XOR 3 and two directed cycles (2310 and 3201) have disjoint optimal openings on every edge.

| Weights | XOR 1 | XOR 2 | XOR 3 | Cycles |
|---|---:|---:|---:|---:|
| Initial | +14.93% | +15.13% | +18.39% | +15.94% |
| Paired training | +19.45% | +8.26% | +19.44% | +15.36% |
| Conventional training | +5.58% | +17.48% | +20.73% | +14.48% |

Only **one of 36** policies changed sign between XOR 2 and 3. At paired seed 179, the changes were −8.67% and +29.61%. Its joint return probability differed as well, 0.05412 versus 0.02515. An [independent calculation](../tools/gradcheck/evidence/quartet.json) recovered every assignment directly from all four menus. The [complete results](../results/quartet/permutation.csv) include all 324 model–assignment combinations. The [summary](../results/quartet/summary.csv) includes ranges and counts. The largest norm discrepancy in the selected complete-path derivative checks was below $2\times 10^{-14}$ after scaling by the larger of 1 and the reference norm.

### A post hoc controlled comparison

After seeing these scores, we tested a stronger condition. For every episode require its XOR 2 partner with probability $q$ and its XOR 3 partner otherwise. Under this restriction every distribution on permutations has probabilities

$$
(q-t,1-q-t,t,t),\qquad 0\le t\le\min(q,1-q),
$$

on assignments `2301`, `3210`, `2310` and `3201` respectively. A string gives the four partner indices in order. To see completeness, enumerate the two bijections in each direction between settings {0,1} and {2,3}. The marginal constraints force the two opposite cycles to have the same probability.

At fixed $q$, changing $t$ preserves the entire distribution of every episode's own trajectory, assigned partner identity, partner trajectory and individual gradient. The whole-batch assignment draw is independent of the episodes. All assignments have the same expected gradient, so the variance trace is linear in their probabilities. Checking the two endpoints at every $q$ therefore suffices. [All 36 cases](../results/quartet/marginals.csv) were scanned. Exactly one, again paired seed 179, allows opposite variance changes, for $0.739315<q<0.773431$ approximately.

For $q=3/4$, draw uniformly from either row of the next table, with repetitions as shown.

| Assignments | Trace | Change from no partner |
|---|---:|---:|
| `2301`, `2301`, `2301`, `3210` | 1.32862 | +0.897% |
| `2301`, `2301`, `2310`, `3201` | 1.31213 | −0.355% |

The conventional trace was 1.31681. These are numerical comparisons for a selected checkpoint and one finite family. They show why per-episode records without their joint assignments can lose the sign of an effect. They do not imply that changing assignments improves training.

## Reproduce

The scalar checks need only Python. The neural reconstruction uses the [research setup](reproduce.md) and the main checkpoint inventory. Use a fresh destination for a full rebuild.

```sh
python -B -S -m tools.check_quartet --through 4 --verilog
python -m experiments.quartet results/quartet --tables-only
python -m experiments.assignment results/quartet
python -m experiments.native
python -m experiments.quartet work/fresh-quartet
python -m experiments.assignment work/fresh-quartet
```

The [new training study](../experiments/PARTNERS.md) asks a separate question using repeated draws in the original circuit generator. See the [prior-art audit](research/novelty.md) for the distinction between effects on reward contrasts, individual score contributions and gradients averaged across a batch.


## On the actual training pool

The [variance experiment](../experiments/VARIANCE.md) holds the weights still. We sampled 128 independent training minibatches for each of 36 checkpoints and two budgets, then recomputed the conventional, matched and shuffled estimators on the same trajectories. Half the squared distance between two independent gradients estimates the trace of their covariance. The check covers the full set of trainable parameters before clipping and the optimizer.

| Weights | Three measurements | Four measurements | Both budgets | Both budgets, shuffled |
|---|---:|---:|---:|---:|
| Initial | −16.55% | +8.81% | −3.67% | +8.00% |
| Paired training | −1.42% | −5.15% | −2.39% | +24.82% |
| Conventional training | −3.50% | −12.33% | −5.78% | +26.24% |

Values are percentage changes in variance trace against the conventional estimator at the **same weights**. The pooled comparison weights the budgets equally before forming the ratio. The matched estimate was smaller than the shuffled estimate in all 72 panels. At initialization it helped at one budget and hurt at the other. At the paired checkpoints, the pooled interval against the conventional estimator was [−6.15%, +1.73%]. The moving baseline here is replaced with a fixed pilot estimate for the trained policies. The calculation asks about future noise at those weights.

[All intervals](../results/variance/variance.csv) · [Samples](../results/variance/draws/) · [Independent reconstruction and derivative checks](../tools/gradcheck/README.md)

## Changing the assignment throughout training

For every circuit and fault draw, run each menu twice with independent action draws. The four trajectories in order are $L_1,R_1,L_2,R_2$. Compare the following assignments. The one-based indices in this table name the other episode whose centered return enters each acquisition gradient.

| Rule | Partner assignment | Optical certification | Difference from conventional, pp |
|---|---|---:|---:|
| Conventional | None | 70.50% | — |
| Reciprocal | 2, 1, 4, 3 | 70.05% | −0.44 [−1.26, 0.34] |
| Cycle | 2, 3, 4, 1 | 70.47% | −0.02 [−0.92, 0.90] |
| Average | Both opposite returns, equally weighted | 70.13% | −0.36 [−1.17, 0.49] |

The focal difference, **cycle minus reciprocal**, was +0.42 percentage points [−0.57, 1.46]. The change from reciprocal to averaging was +0.08 [−1.05, 1.19]. Intervals use the paired 10,000-draw bootstrap over twelve training seeds and 320 optical systems. Every run used 384 updates and 96 episodes per step, with 24 independent system draws in each batch. This differs from the 48 draws in the primary study. These are exploratory results. The optical sample was already familiar.

### What the comparison holds fixed

At fixed weights and past training state, the law of each individual contribution is identical under reciprocal and cycle. Either opposite return is an independent draw given the system and truth. Their dependence across episodes can differ. Switching the two independent realizations on each side gives four equally likely relabelings in each four-trajectory group. Averaging either assignment across those orderings produces exactly the average rule. Total covariance therefore puts its pre-clipping covariance below or equal to both single-partner covariances in every direction.

This says nothing about the conventional estimator. Once updates differ, so do weights and future action distributions. Even this variance guarantee did not translate into a measurable training advantage.

[Design](../experiments/PARTNERS.md) · [Fitting logs and weights](../results/partners/weights/) · [Policy scores](../results/partners/tables/policies.csv) · [All 120 contrasts](../results/partners/tables/contrasts.csv) · [Raw paths](../results/partners/paths/)
