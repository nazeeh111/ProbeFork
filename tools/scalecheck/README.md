# Independent replay of size transfer

This check starts from the [frozen protocol](../../experiments/scale/PROTOCOL.md),
the [training roster](../../experiments/run.json), the 120 original
[checkpoints](../../results/weights/) and seven masks in the
[ratio example](../../paper/first-horizon.tex). It reconstructs the conditional
tasks, policies and measurements without importing the scale experiment.
The comparison with the released scores follows the computation.

## Reproduce the comparison

Use Python 3.11 or later from the repository root. Replay requires NumPy and
CPU PyTorch. The independent run here used Python 3.12.13, NumPy 2.5.5 and
PyTorch 2.15.0 on arm64. Floating-point kernels on a different CPU or version
can change score bytes. The decision comparison is exact.

~~~sh
python3 -B -m tools.scalecheck
~~~

The default run keeps the reconstruction in memory. To retain a separate
run, choose a fresh directory. The first command below finishes
before opening any reference results. The second checks that saved run.
The optional third command checks the tie arithmetic by forward propagation.

~~~sh
python3 -B -m tools.scalecheck --independent --save work/scalecheck/replay
python3 -B -m tools.scalecheck --read work/scalecheck/replay
python3 -B -m tools.scalecheck.forward work/scalecheck/replay
~~~

The retained files are `replication.json` with rational totals and input
digests, `scores.npz` with raw and rounded scores, and one NumPy archive for
each of the 24 graphs. Set aside about 120 MiB for these files.

For just the [public handoff check](bridge.py), the standard library suffices.

~~~sh
python3 -BS -m tools.scalecheck.bridge
~~~

The handoff check calls [Mixture.residual](../../probefork/mixture.py)
at one 29-reading history per threshold, boundary rule and arm. It compares
the sorted complete words with the independently decoded rows and checks
3,744 name mappings, the test order, parity corrections and all one-step
survivor sets. The handoff is checked separately from scoring.

## How the calculation works

- [tables.py](tables.py) decodes each 30-row response from the original column
  masks. It constructs the six-row seed and both guarded populations, expands
  the three remaining tags and removes the known prefix parity. Each threshold
  gets the sum of the binomial multiplicities of its contributing 29-bit
  prefixes. The script checks all local optimal counts and the four full
  optimal counts against the [finite reduction](../mixture/crosscheck.md).
- [graph.py](graph.py) generates every state reachable by an informative test,
  using Python integers for row sets. Distinct complete words allow a direct
  calculation of the 34 features. Hamming-distance shells count neighbors.
  Unions of sides by increasing size give the largest minimum containing side.
  For each candidate split the two sides are ordered lexicographically,
  interleaved and packed as float32. The bank contains 14,844 distinct vectors
  from 449,786 actions across 164,364 states.
- [models.py](models.py) reads the tensor archive header and float32 data
  directly, checks the mode and seed, and reproduces both initial policies for
  each seed. It implements the network algebra with PyTorch CPU operations.
  The restricted scorer zeros coordinates 20 through 31 after deduplication.
  Ordered blocks contain at most 2,048 feature vectors. Finite logits are
  promoted to float64 and rounded to integer units of $10^{-5}$, ties to even.
  In the original run 42 of the 2,137,536 scores were exactly halfway. The
  verifier checks these cases by rounding exact rational representations.
- [recursion.py](recursion.py) works backward through the state graph. The
  randomized policies choose uniformly among all maximizing informative tests
  at every step. A rollout maximizes the sum of the base policy's expected
  child success counts, then uses its own rollout choices in the children.
  The entropy policy with an exact suffix maximizes success during the last
  two purchases. The oracle alone breaks success ties by minimum cost and
  stops in a hopeless cell.
- [aggregation.py](aggregation.py) sums the exact counts for each regime
  multiplied by the number of compatible prefixes. Division by the full
  population gives per-name means within each instrument. The instruments
  have equal weight and the two comparisons share the same 50,000 paired
  training-seed resamples. The linear quantiles are 0.0125 and 0.9875.
  A separate calculation uses integer resampled sums and rational interpolation
  between adjacent order statistics to check both intervals.

## What the comparison verifies

[comparison.py](comparison.py) checks the complete [evaluation archive](../../results/scale/).
The feature bank, 144 ordered score vectors and all 24 graph files agree
byte for byte at the array level. The graph comparison covers the column and
survivor masks, node sizes, remaining budgets, child links, feature indices,
policy names, action sets, metric names, denominator and totals. A separate
scalar Bellman calculation checks the optimal count and minimum cost at every
node. The 48,158,652 policy-state entries include 31,040,468 nonempty choices.
Of those, 22,844,269 have multiple maximizing actions. These are graph counts.
The reported tie outcome weights the decisions by the probability of a visit.

[records.py](records.py) checks the evaluation manifest and all 8,966 table
rows, including exact fractions and the accompanying decimal values. It
checks the two interval endpoints to absolute tolerance $10^{-15}$, the sign
of every seed difference and the recorded decision against each control.

## Exact arithmetic for ties

After $6-h$ informative purchases at most $h+3$ of the nine columns can still
be informative. At $h$ remaining purchases the script represents every sum
over names with the integer denominator

$$
D_h=\prod_{j=1}^h \operatorname{lcm}(1,\ldots,j+3).
$$

Every possible tie size divides $D_h/D_{h-1}$. The program adds the child
numerators of the tied actions and multiplies by that ratio divided by the tie
size. For cost and tied decisions it also adds the immediate number of
affected names times $D_h$. With $D_6=38{,}407{,}219{,}200{,}000$, even
$242\cdot 6D_6$ fits in signed 64-bit arithmetic. The sum before scaling
fits as well since the number of summands never exceeds the step ratio.
The binomial aggregation uses Python integers and rational numbers.

The four reported quantities in order are certifications, purchases, decisions
with more than one maximizing action, and certifications with optimal
continuation after the first residual choice. Per-regime and per-instrument
totals count residual purchases. The per-policy and seed-mean outcomes include
the 29 compulsory measurements. The first-choice quantity still charges the
first residual test against the six-test budget.

[forward.py](forward.py) also tests these quantities by propagating exact
path probabilities from the root, using Python fractions throughout.
It checks that total probability over names stays constant at each depth.
The check covers all 293 policies on the smallest distance-one left menu
and another 106 policy–table pairs on two larger menus. It makes 538,214
visits to states with positive probability.

The 29-bit prefix is specified in advance. The learned policy sees a table
with nine tests, six purchases left and 48 to 242 names. This evaluation
does not require the network to discover a reduction from 38 tests.

## Replicated contrasts

On the distance-one mixture the direct paired policy certified 15.8909% of
names, compared with 12.8880% at initialization and 15.7651% with conventional
training on the matched systems. Differences and intervals are in percentage
points.

| Paired policy minus | Mean | Two-sided 97.5% interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Initialization | 3.0029 | [2.1474, 3.9801] | 12 / 0 / 0 |
| Conventional training | 0.1258 | [−0.5551, 0.8589] | 7 / 0 / 5 |

The interval against conventional training includes zero. These comparisons
describe variation across training seeds on the fixed family.
