# Separate replay of the setting-copy and lookahead experiments

[Analysis plan](../../experiments/refinement/PROTOCOL.md) · [Copy results](copies.json) · [Exact depth results](depth.json) · [Smooth-score limit](REPLICATION.md) · [Loss by decision](where.json)

The two questions pull in opposite directions. A policy should keep its choice when names for a setting are duplicated uniformly. It should sometimes change that choice when the sensor changes the correspondence between records and specimen names. Here the same fitted controllers can be tested for both behaviors.

## What was independent

The [search](search.py), [depth construction](depth.py) and [copy replay](copies.py) use NumPy and the standard library. They read the original circuit weights, paired aperture inputs, original deployment records and the local protocol. They reconstruct the two-address tables from the mathematical definition and compute their prices by optimization. No package policy, simulator, study code or new refinement results enter these calculations. Their numerical receipts were fixed before inspecting the new study implementation or results. The [comparison](compare.py) and [public API checks](invariance.py) followed this step.

This is an independent implementation within the project. Shared inputs include the trained parameters, original cohort, tie priorities, random number library and scoring specification. No additional training or external replication took place.

## Reproduce

From the repository root with NumPy 2 and Python 3.11 or later, run the following.

~~~sh
python -B -m tools.refinecheck.compare
python -B -m tools.refinecheck.invariance
python -B -m tools.refinecheck.depth
python -B -m tools.refinecheck.copies
python -B -m tools.refinecheck.where
~~~

The first command compares the frozen receipts against every published policy row and the trial files. The second exercises the portable planner. The next two regenerate the independent results. Add `--record work/new-replay` to either regeneration to save full decision arrays to a fresh directory. Choose a different directory for each. The last command prints the separate exploratory loss analysis for comparison with [the stored counts](where.json).

## Duplicated settings

We explicitly expand each pair of prediction tables, check equality of multiplicities and recover the original columns by distinct setting vectors. For the uncorrected policy we store a cell only once and evaluate the expanded leaf by multiplying its mass by the number of copies. We compute action values by reduction over valid split edges. Full scores propagate before rounding. For deployment we round to integer millionths, then apply the fixed priority shared by all actors and both arrangements. The rollout stores the chosen indices and answers in an exact transcript code. Thus a changed sequence counts even when the final candidate set is unchanged.

All **4,014,080** trial-policy records matched. The replay checks the trees, final survivor masks, purchases, public outcomes, and the separate positive or negative predictions of the learned utility. It checks 564,480 paired counts across nine metrics, the 196 policy rows, 12 aggregate rows and all eight crossed interval comparisons. The two bootstrap implementations agreed when one directly gathered each draw and the other used seed multiplicities. A setting copy contributes no extra trial.

### What the last reader would see

With 16 copies of each setting, the 24 Plan fits win 175,166 of 491,520 cases using the exact report interpreter. At the reached leaves the smooth head predicts a negative sign on **every** trial, including all 175,166 successes. With no replication there were 176,260 successes and zero sign errors. Changing the meaning of the sign is different from changing the ranking of terminal utilities per world. That ranking is preserved exactly. The [derivation](REPLICATION.md) gives a finite bound for the hand score even though its sign remains correct at every multiplicity.

### Correcting the representation

The CanonicalPlanner checks cover 17,920 decisions on the 640 arrangements at four copy factors, rotating over the 49 comparison heads. They also cover 1,372 decisions in the uncorrected portable implementation. All corrected decisions agree with their corresponding original two-setting deployments. The test rejects 48 invalid inputs, including inconsistent survivors of identical settings and certificates omitting a repeated label. Exact rational arithmetic checks the affine identity for 44,688 coefficient, geometry and multiplicity combinations.

Preserving unequal weights matters. In each of 640 tests an interleaved set of six copies of one setting and three of the other reduces to weights two and one. The first discriminating case in this sweep is arrangement A of `aperture-00002` with `plan-26005`. A uniform prior over the two distinct tables chooses test 5. The frequency-preserving 2-to-1 prior chooses test 1. This is a change of probability law.

Of the 640 arrangements, 620 admit eight nonempty leaves while keeping both world copies of every name together. A decision recursion checks the feasibility by allowing only tests on which both settings agree throughout the current cell. In every one of these 620 cases the smooth hand policy at 16 copies has eight leaves and never separates copies of the same name, as implied by the [finite bound](REPLICATION.md).

## Exact lookahead calculations

At each node average over its maximizing actions. With $m$ tests and $h$ purchases left, the denominator of each expected count or total expense divides $\operatorname{lcm}(1,\ldots,m)^h$. The implementation uses integers in those units up to the root. It separately tracks minimum and maximum success and expenditure over all local tie choices. The [receipt](depth.json) gives each result as a reduced fraction or integer. Reached decisions use exact uniform probabilities on the tied maximizers of the specified rounded floating-point action values.

Across all four instrument orders the audit matched **10,891,308** maximizing-action masks and all 803 aggregate depth rows. For each tested order, all 73 heads agree on the following combined counts over both arrangements. The last two columns refer to the first purchase with an optimal continuation and to full decision performance.

| Order $k$ | Worlds | Two simulated steps | $k$ steps | Best shared opening | All $k+1$ steps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 72 | 72/5 | 72/5 | 16 | 24 |
| 3 | 176 | 16 | 208/7 | 32 | 48 |
| 4 | 416 | 32 | 544/9 | 64 | 96 |
| 5 | 960 | 64 | 1,344/11 | 128 | 192 |

One simulated step at the root always favors the marker. With two through $k$ steps the maximizing set consists of all $2k+1$ ordinary tests. Each address bit admits a combined $4\cdot2^k$ optimal continuation, while the marker admits only $2\cdot2^k$. Their uniform average gives the $k$-step result. With full lookahead the maximizing set is the appropriate address block. Every local tie choice then reaches the optimal count. These findings concern four constructed sizes and the specified heads. They cannot estimate how frequently a calibration conflict occurs in a sampled population.

## Exploratory follow-up on where the loss occurs

After comparing the primary results, we used the recorded trees to locate each loss. If $V(C,h)$ is the exact number of public wins available in a cell $C$ with $h$ purchases left and the chosen test splits it into $C_0,C_1$, define the local loss by

$$
 V(C,h)-V(C_0,h-1)-V(C_1,h-1).
$$

The losses telescope over a tree. Here they sum exactly to the gap between its count and the count-optimal value. Each missed opportunity is charged once. The [replay](where.py) does this on every stored tree, including the hand score. The Plan totals below use the same 491,520 actual worlds per row and an exact upper bound of 176,328 wins.

| Copies | Wins | First loss | Second loss | Last loss | Last loss from one-world cut |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 176,260 | 66 | 1 | 1 | 0 |
| 2 | 130,261 | 28,256 | 14,960 | 2,851 | 2,168 |
| 4 | 130,744 | 28,083 | 14,958 | 2,543 | 2,073 |
| 16 | 175,166 | 1,110 | 52 | 0 | 0 |

From one copy to two the total loss increases by 45,999. Of this, 28,190 is already lost at the opening, given perfect continuation. The last column is a subset of the preceding column. It gives an interpretable local mechanism but explains only a small part of the total deterioration.

### One counterfactual decision on an actual aperture

Use arrangement A of `aperture-00006`, after tests 1 and 4 both read zero. There are three names left, 6, 8 and 11, with both settings possible for each. Ordinary tests 2, 3 and 5 each isolate one full name. The uncertain test 0 isolates just one of the six worlds. The corresponding final cell types $(s,n)$, with original world mass $s$ and name count $n$, are

* Ordinary split, $(2,1)$ and $(4,2)$. This gives two wins.
* Changed split, $(1,1)$ and $(5,3)$. This gives one win.

For `plan-26001` the total smooth score of the first alternative minus the second is $+3.9361,-1.3302,-0.5063,+0.7928$ for one, two, four and sixteen copies. The ordering of utilities per world never changes. The ordering of their **sums over two children** reverses twice. This fixes the same two readings for each comparison. The study's actual policies can also change their earlier purchases.

To measure how often this opportunity is reached, count each terminal decision with at least three surviving names, both settings possible for every name, an ordinary test isolating one name and an uncertain test isolating one world. A choice of the latter costs exactly one public win. With two copies the Plan policies encounter 2,246 such decisions across all seeds and choose that single world 2,168 times. With sixteen copies they encounter 1,417 and choose it zero times. The [stored counts](where.json) give the comparisons for all three controller families.
