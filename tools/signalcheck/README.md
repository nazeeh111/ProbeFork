# What is one noisy answer worth?

The 38-mask pair reaches **six successes out of 76** at every reliability.
At half strength, the cheapest optimal policy spends 228 measurements
with flips and 439/2 with erasures. Perfect reliability reduces the total
to 188 for either channel. The left limit for erasures is 211.

This is an internal replication of the [last-choice experiment](../../paper/feedback.tex).
The setting and name are uniform over the two tables and their rows. The
controller buys at most $k+1$ readings. Just before its last choice, it
may learn whether a publicly selected test can isolate a surviving name.
A trusted reader knows the true setting and counts a success exactly when
one name fits the purchased readings. Success has absolute priority over
cost. All measurement totals include failures. Divide either total by
$2N$ for its expectation per trial.

The [cost proof](COSTS.md) gives the exact prices for every routing
order. It also identifies which two properties of a general finite
channel determine the count and cost. A [sharp separation](SEPARATION.md)
shows how far apart equal-strength signals can be when only the labeled
laws through the matching order are required. When every fixed batch
agrees, a [second construction](NAMED.md) approaches the same bound
from order two onward. It also gives a different sharp result at
budget two.

## Reproduce

Run from the repository root with Python 3.11 or later. The direct run
uses only the standard library. The comparison also loads the local
package. Progress goes to standard error.

```sh
python -m tools.signalcheck --case seed38
python -m tools.signalcheck
python -m tools.signalcheck --compare
python -m tools.signalcheck --check
python -m tools.signalcheck.extreme --compare
python -m tools.signalcheck.named --check
```

The first two commands compute independent results, the third also tests
the implementation, and the fourth repeats both stages and checks
[verified.json](verified.json). The final two commands verify the
separate extremal examples. On the main checker the optional
`--case` selects `seed30`,
`seed38`, or a family and order such as `core3` or `guard7`.

## Independent construction and optimization

[direct.py](direct.py) reads no precomputed results. Its two seed tables
use the column masks in [first-horizon.tex](../../paper/first-horizon.tex)
and [rows-proof.tex](../../paper/rows-proof.tex). For each order 3 through
7 it builds every core and guarded word from the context and payload bits.
It checks distinct full words, identical fixed diagnoses by name and equal
batch profiles over all subsets. It also finds the first order with unequal
labeled counts.

For every purchased subset and reachable answer pattern through depth
$k$, the solver retains the complete menu of next outcomes. Constant
tests and early stopping are legal. It shares work between states with
identical menus of consequences. For each signal symbol it tries stopping
and every unused final test, counting singleton projections in each arm
directly. It weights those counts and the charges by the conditional
probability of the symbol. A flip is correct with probability
$(1+\lambda)/2$. An erasure delivers the true answer with probability
$\lambda$. All comparisons use integers after clearing the denominator.

A fixed policy has affine expected success and cost. To recover the full
curves, the solver compares policies infinitesimally to either side of a
rational strength. It maximizes success and its directional derivative,
then minimizes cost and its directional derivative. Different optimal
success lines at the ends of an interval intersect inside it. Splitting
there and repeating finds any intervening policies. Within one optimal
success line the same argument uses the lower envelope of costs.
Agreement of both endpoint witnesses certifies that entire open interval.
At a breakpoint the solver reoptimizes without derivatives, since an
extra policy tied for success at that point can lower the cost.

## Results and scope

| Rows per setting | Optimal count | Flip cost below 1 | Erasure cost below 1 | Either cost at 1 |
| --- | --- | --- | --- | --- |
| 30 | 3 | 112 | $112-7\lambda$ | 105 |
| 38 | 6 | 228 | $228-17\lambda$ | 188 |

For the core the optimal pooled count is $N(1+\lambda)$. The guarded
curves have no interior breakpoint at order 3, two at order 4
($1/4,1/3$), and three at orders 5 through 7 ($1/6,1/4,1/3$).
At order 6, strength $1/4$ gives 165 successes out of 272.

At order 7 the solver also repeats the full optimization with test 5
required first, as in the family controller. At zero strength that raises
the minimum total from 2,432 to 2,688 on the core and from 2,792 to
2,932 with guards. Success is unchanged. For every positive strength the
prices agree in these two cases. These finite checks do not establish
the general reduction to smaller orders.

In the receipt, `open` rows give the interval boundaries, then intercept
and slope for success, then intercept and slope for purchases. The
`erase_open` field records any different erasure lines. The `points`
rows give strength, success and minimum purchases at every boundary.
The `known` entries are the separate single-setting optima and costs.

## Implementation checks

Only after the direct run, [compare.py](compare.py) checks the public
curves and prices and replays the policy on all names and all signal
outcomes of positive probability. It uses both channels at the endpoints,
all breakpoints, both trisections of every open interval, and the extra
strengths in [audit.py](audit.py). Order 7 also gets a separate comparison
with the unrestricted table oracle.

The replay verifies each distinct terminal report and challenges it
with a false identification and a smaller budget. It enumerates every
integer ticket of the channel sampler with a temporary deterministic
source, then restores the real generator for representative seeded
episodes on the families. These episodes check readings, disclosure
timing, repeat observations, final grades and rejection after submission.
The exact totals come from the weighted walk over all outcomes.
