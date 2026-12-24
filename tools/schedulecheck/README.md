# Independent checks of shared deadlines

Run from the ProbeFork repository root with Python 3.11 or later. Both commands work with site packages disabled and write no files.

```sh
python -BS -m tools.schedulecheck.reference
python -BS -m tools.schedulecheck.api_probe
```

The optional comparison opens the saved audit only after recomputing the results.

```sh
python -BS -m tools.schedulecheck.reference --evidence results/audit/pooled.json
```

For a faster run, add `--max-copies 8 --lifts 0`. This shortens the finite schedule comparison and skips additional parity bits. The large-deadline certificate still runs.

## What to expect

| Check | Expected result |
|---|---|
| Two devices, nine purchases, arm B | Best serial 360 of 576, explicit policy 368, unrestricted optimum 384 |
| 128 devices, 608 purchases, arm B | Best serial 0.572853, feasible delayed policy 0.580645 |
| Critical deadline at zero offset, arm B | Limiting success about 0.521780 for serial and 0.536570 for interleaved testing |
| 9,600 devices, 45,400 purchases | Optimal A success exceeds optimal B success by more than **98.1556 percentage points** |

The delayed policy always minimizes expected remaining time. It provides a lower bound for unrestricted interleaving. At two devices this policy scores 334. Optimizing the final device for the actual time left raises that score to 368.

## How the calculations differ

`reference.py` starts from the printed column masks. Both examples have distinct complete signatures. The reference groups conditional row sets by the available pairs of child games, retaining named tests for forced moves. To optimize a serial schedule it assigns the next devices' whole success curve to each resolved leaf, then solves the current device one test at a time. A separate recursion allows switching devices after each response. This checks the delayed schedule against every mean-minimizing interleaving through four devices and all deadlines. The default run checks both designs through matching order five.

The 44 and 43 depth histograms come from deterministic complete trees using only informative tests. To certify the maximum of $\mathbb E[z^D]$, the reference compares each histogram with the proposed winner after the substitutions $z=x/(1+2x)$ and $z=(1+x)/(2+x)$. Clearing the denominators gives 174 integer polynomial comparisons. Every difference has nonnegative coefficients and a positive coefficient for distinct histograms, proving strictness inside each interval. At $z=1/2$ all these histograms tie.

For the large fleet, the reference computes the cumulative mass through degree 7,000 of $(9+13x+2x^2)^{9600}/24^{9600}$ by conditioning on the number of quadratic factors. This attainable A probability exceeds 0.999588605379. The B discount $z=24/25$ gives a universal upper bound $(7277/7500)^{9600}(25/24)^{7000}<0.018031813573$. Both comparisons use exact fractions. Numerical integration checks the limiting Gaussian probabilities separately. Saved integer counts and rational strings must match exactly. The tolerance for displayed decimals is $10^{-13}$.

`api_probe.py` replays all 576 ordered hidden pairs in `PooledEpisode`. Test 5 is measured on each device. Finish a device that answered one if possible, then spend the remainder optimally on the other. The success counts for 00, 01, 10 and 11 are 91, 97, 97 and 83. The probe also checks `Completion` and `DepthLaw` against the independent calculations and tests `PooledOracle` with duplicate signatures. The probe prints rounded success probabilities of specific trees. The discount bound above covers every B strategy.
