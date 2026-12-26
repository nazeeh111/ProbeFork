# Reconstructing two recorded libraries

[Analysis plan](../../experiments/archival/PROTOCOL.md) · [Sources and license](../../probefork/data/recordings/CREDITS.md) · [Independent counts](receipt.json) · [Strict losses](margins.json)

The check starts with the original airfoil and infrared files, paired comparator designs and 48 frozen circuit fits. It rebuilds the predictions and scores before reading the released evaluation results. It imports no simulator or study code. NumPy supplies the prescribed random streams. PyTorch initializes the 24 untrained controls. These dependencies and the underlying data are shared between implementations.

~~~sh
python -B -m tools.archivalcheck.metrics
~~~

This checks every deployment and summary, including the follow-up on unnecessary purchases and the analytic margins below. To reconstruct just the planned outcomes without reading any new evaluation files, run `python -B -m tools.archivalcheck --print`. The input weights digest in the plan orders the files by **basename**, then serializes each as a lowercase checksum, one space and basename.

## What is compared

1. [Measurements](measurements.py) reads every recorded channel value as an exact rational. It rebuilds the disjoint groups from the original shuffles, verifies record indices and thresholds, checks polarity and confirms every test column. Additional checks cover the unchanged ordinary readings, the resolving and control partitions, the stratified intersections and the exclusion of trivial within-cell relabelings.
2. [Decisions](decisions.py) enumerates all 128 fixed subsets and records the least size proving each name in each setting. A value of 8 marks impossibility with seven tests. Six additive lexicographic optimizations give the two optimal success counts and costs, and the two endpoints of public success over assisted optima with and without minimizing cost. Forcing each of the seven tests first gives separate prices. Failures count toward costs.
3. Smooth evaluation propagates unrounded maxima through simulated children for all heads together, then rounds at actual decisions. The check expands both branches of every tree, validates that its leaves partition the 32 possible worlds and compares the resulting charges, survivor sets and success masks. A public success requires one name across both settings. An assisted success needs one name on the actual setting.
4. [Statistics](statistics.py) keeps both budgets, all policies and all four designs of a group together. Each bootstrap draw forms the Cartesian product of seed and group indices with multiplicities. It evaluates exact integer sums before linear percentile interpolation and also drops each source group in turn. The [table check](metrics.py) allows an absolute error of $5.1\times10^{-13}$ for published fractions rounded to twelve decimal places. All counts must agree exactly.
5. [Stopping](late.py) independently classifies each purchase after the first decisive history. Beyond a proved name or an irreducible failure, a deadline can also make an outcome inevitable. The test searches for a fixed subset of the remaining size that separates any one surviving world from all surviving names other than its own. Any successful adaptive path gives such a subset, possibly padded to size.

There are 20 airfoil and 132 IRAS designs, for five and 33 disjoint source groups. Each contributes four designs. Every observation, terminal judgment and charge matched in **768,512 policy trials** and **2,633,944 purchases**, including repetitions across policies. The 760 group records, four sets of transfer bounds, 40 method summaries, 40 cost decompositions and 36 contrasts agree.

## A failure on the larger budget

At three purchases all 24 Plan fits attain the public count optimum on each of these designs. The hand score does that at both budgets. The exact public planner also minimizes purchases. Matching its count can still be expensive.

| Archive | Purchases | Public optimum | Mean Plan wins over seeds | Optimal mean cost | Plan mean cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Airfoil | 3 | 236 / 640 | 236 / 640 | 2.844 | 3.000 |
| Airfoil | 4 | 356 / 640 | 354 / 640 | 3.306 | 3.946 |
| IRAS | 3 | 1,558 / 4,224 | 1,558 / 4,224 | 2.848 | 3.000 |
| IRAS | 4 | 2,807 / 4,224 | 2,806.375 / 4,224 | 3.631 | 3.966 |

In an exploratory inspection after freezing the reconstruction we located every Plan shortfall at four purchases. Each affected run loses exactly one identification out of the 32 on that design. In 62 of the 63 cases the opening still permits an optimal continuation.

| Design | Affected Plan seeds out of 24 | Public optimum | Smooth planner | Minimum certified score separation |
| --- | ---: | ---: | ---: | ---: |
| airfoil-paired-01-2 | 24 | 20 | 19 | 0.335725 |
| airfoil-paired-03-2 | 24 | 22 | 21 | 0.106253 |
| iras-paired-21-1 | 14 | 18 | 17 | 0.018426 |
| iras-paired-25-3 | 1 | 24 | 23 | 0.218408 |

The last column compares the best analytic smooth total to the highest smooth total attainable by a **publicly optimal** tree. It is in unnormalized utility units, with lower bounds rounded down. The conclusion holds both for trees required to split whenever possible and for trees allowed to stop early. Every affected head passes the [four sign tests](../leafproof/README.md). Thresholding those signs and replanning restores the public optimum. Simply changing the tie priority cannot repair these losses.

### Where the policy loses its opportunity

At a reached history, subtract the best public count after the actual next action from the best count at that history. The difference is nonnegative. Summing over visited decision nodes telescopes to the total shortfall of that tree, because every child count appears with both signs except at the terminal leaves. Each nonoptimal tree above contains exactly one node with a positive difference.

| Design | Earlier readings (test, bit) | Surviving worlds | Plan test | Better tests | Best public counts after these choices |
| --- | --- | ---: | ---: | --- | --- |
| airfoil-paired-01-2 | (3, 1) | 22 | 5 | 0, 1 or 4 | 9 vs. 10 |
| airfoil-paired-03-2 | (6, 0) | 18 | 3 | 1 | 11 vs. 12 |
| iras-paired-21-1 | (6, 0), (0, 0) | 16 | 2 | 5 | 3 vs. 4 |
| iras-paired-25-3 | None | 32 | 5 | 6 | 23 vs. 24 |

Test indices start at zero. On both airfoil designs all seeds lose at the second decision by buying the uncertain channel. These are selected failures. They do not establish that an earlier purchase of the uncertain channel is generally a bad strategy. Replay the [conditional prices](paths.py) using only the standard library.

~~~sh
python -BS -m tools.archivalcheck.paths
~~~

### Input precision

The same replay checks all six common channels and both versions of the uncertain channel on each library. Each comparator acts on $v_i-v_j$ with fixed threshold $t$. If every stored channel moves by less than $|v_i-v_j-t|/2$, the comparison remains unchanged by the triangle inequality. The minimum of these bounds across all designs and names is **0.0025 dB** on airfoil and **0.001725** in archived normalized IRAS units. These radii refer only to perturbations of stored numbers at fixed thresholds. They give no estimate of instrumental noise or calibration accuracy.

### How the margin is certified

[Integer bounds](margins.py) take the stored binary64 coefficients as exact rationals and independently enumerate public-world sets. A cell with $s$ worlds and $n$ names contributes $3s\tanh(4(a+2b(s-n)+cs)/s)$. Put $x=8|a+2b(s-n)+cs|/s$. We enclose $\exp(x)$ in units of $10^{-24}$ by rounding every term multiplication outward through order 80. If $t_{80}$ bounds the last term above, the remaining tail is at most

$$
 t_{80}\frac{x}{81}\frac{1}{1-x/82}.
$$

The code requires $x<82$. Monotonicity of $(z-1)/(z+1)$ and the original sign give a lower and upper bound on the cell's utility. Adding bounds at children and taking maxima at decision nodes propagates these enclosures. At each node also track the public maximum and the largest upper bound compatible with attaining it. A positive difference between the unrestricted lower bound and that restricted upper bound establishes strict loss.

A second test permits every action whose upper bound reaches the best lower bound minus one millionth. This includes all possible ties after rounding exact totals for deployment. The minimum and maximum public count across this superset agree on every affected design and seed. The [receipt](margins.json) lists the margin in millionths followed by those two counts under each stopping rule. The certificate concerns analytic scores and their stated rounding. The independent path check separately covers the actual floating-point decisions.

These are finite historical libraries. The small group count, particularly for airfoil, limits extrapolation. The [archive credits](../../probefork/data/recordings/CREDITS.md) describe the recorded observations, comparator transformations and source limitations. Derived data retain CC BY 4.0 attribution to Brooks, Pope and Marcolini and to the Infra-Red Astronomy Satellite project.
