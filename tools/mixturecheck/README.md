# Which readings require knowing the instrument?

For this threshold family, seeing the forecasts can save measurements.
It never raises the optimal success count at the first unmatched budget.
Knowing the arm at the start can raise the count on the distance-one
boundary. The union boundary removes that loss for all $t\ge3$.

## Model

Choose one arm A or B with equal probability, then choose a uniform name
from the common population of $N$ names. The reader knows the construction,
boundary rule, threshold and indexed test menu. There is one specimen.
Actions buy distinct noiseless binary tests or stop. On stopping, a trusted
verifier that knows the arm uses the selected tests and their actual answers.
It awards a success if exactly one name survives. It returns no information
before stopping. Choosing to stop on a larger set earns zero. Costs include
all purchases on unsuccessful as well as successful paths.

Three information sets are compared.

* **Raw** uses one common policy observing just its choices and answers.
* **Counts** additionally sees the pair of candidate counts for answers
  zero and one to each available test, under the actual arm.
* **Known** learns the arm before its first purchase.

A policy may adapt to the full available history and can compute either
arm's predictions from the model. Randomization offers no gain in expected
score since a randomized policy mixes deterministic trees. For each
information set the primary objective is the maximum number of successes.
The secondary objective minimizes total cost among policies attaining that
number. Both totals are over the $2N$ equally likely arm and name pairs.
Divide both by $2N$ for expectations. A column for one specified arm uses
$N$ instead.

The calculation assumes the indexed presentation, with no hidden
permutation, polarity changes, reset seed or privileged observations.
It concerns test choice with a trusted final verifier. It does not
require the reader to name the specimen without knowing the arm.

## Why the forecasts cannot add successes

There are five ordinary bits at indices 0 through 4, $t$ tag positions
starting at 5, and one distinguished test $e$ masked by the tag parity.
Write $k=t+2$. The budget is $k+1$. The inputs are the 30-row and
six-row seeds and the two boundaries specified in the
[mixture check](../mixture/crosscheck.md). The distance-one rule uses
32 rows on the boundary. The union rule uses 22.

Only changed singleton sites contribute to differences in labeled counts.
In every tag slice these sites are 7, 15, 23 and 31. Their three low
bits are all one. Bits 3 and 4 vary freely. The A answer to $e$ there
is the parity of bits 3 and 4 and the tags, and B gives its complement.
Consequently a batch can have unequal labeled counts only if it contains
the entire set

$$
Q=\{3,4\}\cup\{\text{all tags}\}\cup\{e\},\qquad |Q|=k+1.
$$

Indeed, omitting $e$ leaves identical readings by name. Omitting any
other member of $Q$ cancels the signed singleton contribution in pairs.

At an adaptive history of $d$ readings, each proposed answer count is
a labeled count on $d+1$ tests. Thus up to $d=k-1$ every displayed
forecast can be computed from the raw history without knowing the arm.
At $d=k$ the two live sets still have the same size $n$, and there can
be at most one available test with different forecasts. To differ, that
test must complete $Q$.

For $n=1$ the verifier already certifies. For $n\ge2$ a binary split
earning any successes earns exactly two if $n=2$ and exactly one
otherwise. If a test with common forecasts earns a success, it is
optimal on both arms. If none does, the sole test with differing
forecasts, when present, attains both arms' best counts. When no such
test exists one can stop. This supplies a common last decision without
the forecasts at every history. It establishes equality of the raw
and counts optima for successes for every tag count and threshold in
the family.

**A cost difference is possible.** With three tags, threshold 3 and
the distance-one boundary, read the tags as 000, test 3 as one and
$e$ as zero. There are seven names per arm. Tests 0, 1 and 2 split
them as $(5,2),(3,4),(2,5)$ on both arms. Test 4 gives $(1,6)$ on
A and $(2,5)$ on B. A raw reader must buy test 4 on both arms to get
the one available success. A reader with forecasts can stop on B.
The pooled cost of this decision falls from 14 to 7.

## Why a prescribed tag prefix preserves the count

For $t\ge3$, an optimum for successes can start with any prescribed
$t-3$ tags in a fixed order. First consider raw control. Pad every
path to $t+3$ distinct queries, extending the tree arbitrarily after an
early stop. Refining a singleton preserves certification, and successes
can only increase. Starting from an optimum therefore preserves the
optimal count. Each path leaves exactly three positions unqueried among
the $t+6$ tests. It must have queried at least $t-3$ tags.

Replace the successive tag queries on each path by the first, second
and subsequent tags of one fixed order. This is implemented by keeping
the simulated tree history, including its original adaptive choices.
At a given leaf, the original and new constraints differ by a
permutation of the tag positions. For each arm separately, permuting
the tags preserves the response multiset because both the slice choice
and parity mask are symmetric. The two leaf counts agree on each arm,
even if different permutations are needed at different leaves. The
terminal verifier cares about singleton status, so the same pooled
count is obtained.

Now purchase the common $t-3$ tags at the start. Supply the saved answers
as the tree asks for them and buy every other requested test normally.
Every padded path uses all those saved answers. This realizes the same
success count within budget. In a verifier that automatically terminates
on a singleton the remaining padding can simply be omitted.

This argument works separately on each known arm. For the counts regime
it suffices to use the raw optimum just constructed, by the common
last-decision proof. The reduction preserves successes. The extra costs
of requiring the prefix are measured below.

For threshold $b$, a particular prefix with $q$ ones leaves three tags,
budget six and threshold $j=b-q$. Its known parity can be removed by
relabeling the two answers to $e$, including their forecast entries.
All $j<0$ cases are the pure six-row seed and all $j>3$ cases are the
pure 30-row seed. If $F(j)$ is the vector of the population and success
counts of this residual table, the full vector is exactly

$$
\sum_{q=0}^{t-3}\binom{t-3}{q}F(b-q).
$$

The coefficients count prefixes. Different prefixes can contain
different numbers of names, so this formula sums counts before
normalization. For a compulsory prefix, sum the residual cost totals by
the same coefficients and add $2N(t-3)$ for the initial purchases.

## Three-tag results

A and B are individual optima. Raw, counts and known are pooled successes.
The final column lists pooled minimum costs in that order.

| Boundary | $j$ | $N$ | A | B | Raw | Counts | Known | Costs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| distance | ≤ −1 | 48 | 48 | 48 | 96 | 96 | 96 | 544 / 544 / 544 |
| distance | 0 | 74 | 50 | 50 | 100 | 100 | 100 | 784 / 784 / 784 |
| distance | 1 | 150 | 40 | 40 | 80 | 80 | 80 | 1,388 / 1,388 / 1,388 |
| distance | 2 | 222 | 25 | 25 | 50 | 50 | 50 | 1,898 / 1,898 / 1,898 |
| distance | 3 | 242 | 20 | 18 | 36 | 36 | 38 | 1,620 / 1,620 / 1,958 |
| distance | ≥ 4 | 240 | 16 | 8 | 24 | 24 | 24 | 1,520 / 1,464 / 1,128 |
| union | ≤ −1 | 48 | 48 | 48 | 96 | 96 | 96 | 544 / 544 / 544 |
| union | 0 | 64 | 50 | 50 | 100 | 100 | 100 | 720 / 720 / 720 |
| union | 1 | 120 | 45 | 44 | 89 | 89 | 89 | 1,332 / 1,325 / 1,278 |
| union | 2 | 192 | 29 | 25 | 54 | 54 | 54 | 1,898 / 1,870 / 1,659 |
| union | 3 | 232 | 18 | 11 | 29 | 29 | 29 | 1,868 / 1,819 / 1,389 |
| union | ≥ 4 | 240 | 16 | 8 | 24 | 24 | 24 | 1,520 / 1,464 / 1,128 |

Only threshold 3 with the distance-one guard loses any successes when
the arm is hidden. Consequently for every $t\ge3$ the deficit in the
pooled count from hiding the arm is exactly

$$
2\binom{t-3}{b-3}
$$

on the distance-one boundary, taking out-of-range coefficients as zero.
It is zero for the union boundary. The conclusions concern these two
seeds and their specified boundaries.

## Thirty-two tags at threshold 16

The budget is 35 and the compulsory prefix has length 29. Counts in
the third column are the same with or without the prefix. The last two
columns are total purchases across both arms, minimized after maximizing
successes. The population per arm is 85,724,536,788 for distance and
79,713,732,888 for union.

| Boundary | Information | Pooled successes | Cost with prefix | Unrestricted cost |
| --- | --- | ---: | ---: | ---: |
| distance | raw | 34,073,664,960 | 5,643,924,450,708 | 5,571,255,029,428 |
| distance | counts | 34,073,664,960 | 5,637,035,734,972 | 5,564,366,313,692 |
| distance | known | 34,209,392,790 | 5,618,641,443,826 | 5,512,451,173,522 |
| union | raw | 34,606,881,435 | 5,303,441,494,308 | 5,219,274,221,662 |
| union | counts | 34,606,881,435 | 5,290,512,890,137 | 5,206,345,617,491 |
| union | known | 34,606,881,435 | 5,199,988,952,191 | 5,053,865,657,199 |

For the union boundary a common reader attains the known-arm success
count while paying more on average. For the distance-one boundary the
known reader identifies an additional 135,727,830 arm and name pairs.
Costs across information sets are directly comparable at equal success
counts. In particular the known reader on the distance-one boundary
has a different primary optimum.

## Independent computations

[Seed construction](./__init__.py) reads the seven masks from
[the ratio example](../../paper/first-horizon.tex) and builds both
boundaries from the singleton and doubleton sites. These checks use
neither the mixture planner nor the earlier release check to generate
reference populations or optimal values.

[Direct recursion](policy.py) stores two sets of live names for a common
history. At a stop it credits one for each arm with exactly one live name.
For a purchase it sums the two child optima and subtracts the two live
sizes from the secondary score. Each state's value is the lexicographic
maximum of (successes, negative purchases). Tests constant with the
same answer on both sets cannot help and are skipped. This also removes
any previously purchased tests. For forecast control an actual difference
between the two menus allows separate final decisions. Earlier differences
would fail the check. The receipt's forecast counts refer to distinct
visited pairs of live sets with a distinguishing final menu. They are
not frequencies under an optimal policy.

The direct search checks all six local thresholds under both boundary
rules. It also checks all thresholds at one and two tags, then compares
all four-tag optima against the three-tag reduction including the cost
inequality. The local tables are small enough to track each name.

[Rolling calculation](dynamic.py) independently enumerates all partial
assignments of the permanent bits using the three possibilities unknown,
zero and one. It records how many tag bits are free and how many of the
observed ones were positive. The budget left is determined by the number
of acquired bits. At zero budget at most three tags are free, so the
routine lists at most eight distinct tag completions and counts compatible
permanent words. At each earlier state it adds child populations and
maximizes over stopping, each permanent purchase and a tag purchase.
The cost and success counts are encoded as one integer by giving each
success weight $2N(k+1)+1$, greater than every possible pooled cost.
It retains two adjacent levels of the free-tag count. The calculation
does not force the prefix. It checks both upgraded arms, both hidden-arm
settings, and the separate base instrument where a complete tied class
is a valid diagnosis. The [planner comparison](planner.py) checks the
public maximum, the minimum cost among maxima and every forced first
purchase for all three instruments at 32 tags.

The remaining sections check observable behavior and deliberately bad
inputs.

* [Conditional values](conditional.py) test ordinary and permuted
  histories against explicit names. They include a masked reading taken
  before most tags, all six residual thresholds in the 32-tag device,
  exhausted or excessive budgets, tied terminal classes, and rewards and
  costs of complete policy runs on small devices.
* [Inverse ranks](ranks.py) count compatible tag strings numerically
  below a candidate tag by a digit recurrence, then count earlier names
  at the same tag. Selected ranks, seeded samples, proofs and every next
  forecast at the inspected histories are checked through 66 tags.
* [Negative cases](negative.py) use site zero immediately below, at and
  above the threshold. A certificate can remain valid across arms if its
  evidence and witnesses remain correct. A changed doubleton supplies a
  case where substituting the other arm's identified name must fail.
  The checks also cover invalid ranks and names, repeated or impossible
  measurements, mutated reports and calls after submission.
* [Optics and command line](interfaces.py) compare the public wave
  simulation with an [independent integer phase calculation](../implicitcheck/optics.py).
  The CLI check invokes the argument parser and entry point in the same
  process, writes one uniquely named optical panel under the ignored
  work/mixturecheck directory and verifies that a repeat export fails
  without changing the file. These are tests of the specified discrete
  optical model.
* [Gymnasium](gym.py) uses the public seeded draw convention to recover
  test order and polarity. It checks every displayed reading, forecast,
  action mask, reward and metadata field on selected episodes. It includes
  shuffled and random-arm runs and populations above signed 64-bit range.
  The seed and private referee state must be hidden in a blind experiment.

## Reproduction

From the repository root use Python 3.11 or later. The core checks use
the standard library. The full command includes both large planners.

~~~sh
python -BS -m tools.mixturecheck --only policies
python -BS -m tools.mixturecheck --only large-distance
python -BS -m tools.mixturecheck
~~~

With Gymnasium and NumPy installed, run the optional section separately.

~~~sh
python -B -m tools.mixturecheck --only gym
~~~

The default compares results with [verified.json](verified.json).
Use the flag `--print` to emit the fresh results, or repeat `--only` for
multiple sections. These are finite checks. The conclusions for arbitrary
numbers of tags use the arguments above.
