# How many bits specify every last test?

Suppose an instrument can answer a fixed batch of $h$ binary tests. On each of the $2^h$ answer words let $n(x)$ be the number of possible names. A winner is a word of count one. The device sends two kinds of initial statistics.

* For each choice of $h-1$ positions, it gives every answer count, summing over the omitted bit. Call such a projection a **face**.
* For each reported subset, it gives the number of winners at each reading on that subset. Reporting even the empty subset gives the total number of winners.

Now fix any last test in the batch and the readings on its other $h-1$ tests. How many names can that final purchase isolate? This is the sum of two winner indicators. The **local coding problem** asks for every such sum, using as few additional bits as possible in the worst case.

[Theorem contracts](BatchChecks.lean) · [Adaptive tree bridge](BatchPlanning.lean) · [Fixed-batch examples](../batchcheck/THRESHOLD.md) · [Python decoder](../../probefork/batches.py) · [Run log](receipt.txt)

## Exact local answer

Let $\mathcal D$ include all subsets of the reported winner subsets. It includes the empty set. Write $K$ for an optional integer cap on names in one batch cell. Choose the first applicable row.

| Condition | Worst-case additional bits |
| --- | ---: |
| Every face belongs to $\mathcal D$, or $K\le1$ | 0 |
| For every subset $A$, either $A$ or its complement belongs to $\mathcal D$, or $K\le3$ | 1 |
| Otherwise | 2 |

Without an explicit cap, omit the clauses about $K$. If winners are grouped by all $r$-subsets, the complementary-pair condition holds exactly when $r\ge\lfloor h/2\rfloor$. With distinct complete words on $h+k$ tests, $K=2^k$ always applies. The [width theorem](BatchWidth.lean) proves sharpness for these words even when the controller also knows **all** labeled counts on any projection omitting at least one primary test.

A symbol alphabet of size one, two or four corresponds to zero, one or two fixed-length bits. In the two-bit regime even three symbols cannot encode all the required yields. The fixed statistics are given beforehand and can be expensive. This result is per batch. It does not lower-bound the sum of message lengths across an instrument.

### Proof guide

1. Every neighboring pair of counts sums to a known number. [`Faces.shift`](BatchContrast.lean) shows that the only freedom left is an integer displacement at the zero word, propagated with alternating signs. Distinct completions have disjoint winner sets.
2. A winner at even parity puts the displacement within one unit of the low endpoint. An odd winner puts it within one unit of the high endpoint. [`two_bits`](BatchCode.lean) sends the endpoint side and the parity of the displacement. If no winner exists, every completion has the same zero indicator.
3. Suppose three different displacements are possible, with winner indicators $L,M,H$ in increasing order. Let $\chi$ be the parity sign. The outer displacements differ by at least two, so $L$ is supported on even words and $H$ on odd words. The signed sum of $(L-H)(L-M)$ is the number of low-end winners.
4. This signed sum is zero whenever all complementary pairs are covered. The direct induction in [`orthogonal`](BatchContrast.lean) splits the two functions $f,g$ on one coordinate. Use
   $f_0g_0-f_1g_1=(f_0+f_1)g_0-f_1(g_0+g_1)$.
   Each smaller signed sum inherits the required vanishing margins. Hence three completions with winners are impossible. [`one_bit`](BatchCode.lean) tests equality with the displacement of any fixed reference completion, shared by both parties.
5. The [cap-three proof](BatchCapacity.lean) gives a different reason why three positive-winner completions cannot coexist. A spread of at least three forces an endpoint without winners. For three consecutive shifts, each cell has either counts $0,1,2$ or counts $1,2,3$ in some order. Their three equally sized winner sets would partition $2^h$ words, which is impossible.
6. [`pair_yields`](BatchLocal.lean) separates two settings when a face is missing. [`four_distinct`](BatchFour.lean) uses the shifts $0,1,4,5$ of the [four-setting example](../batchcheck/THRESHOLD.md). [`compact_distinct`](BatchSharp.lean) realizes the same four winner patterns with shifts $0,1,2,3$ and cap four. The [response panels](BatchPanels.lean) give the constructions with one or two extra bits. Their supports are sets of distinct words. A common naming can align every column except the first primary bit, by matching the two possibilities at each fixed choice of all the other bits.

## What this proves for adaptive diagnosis

The [planning theorem](BatchPlanning.lean) uses the project's [actual tree score](../../formal/Decision.lean). Once the count faces and the final yields agree on every affordable full-length schedule, **each legal adaptive tree** has identical singleton count and total purchases on both instruments. This holds with early stopping. The two instruments therefore have the same feasible score-cost pairs even after any common tree restriction, including a prescribed opening. In particular, maximum count and minimum cost at that count transfer. Schedules index queries in the order in which the tree asks them. A caller storing an unordered batch must permute the entries into that order.

Recovering all final yields is sufficient for optimal planning. A policy may need less information if some choices are irrelevant. This distinction matters with [one spare test](../batchcheck/SPARE.md). A separate lower bound handles the simpler goal of predicting the best count.

## Two spare tests can conceal three scalar optima

[`scalar_contract`](BatchChecks.lean) constructs three instruments for every $h\ge3$ with $h+2$ tests. Give the controller every count on any subset omitting a primary test, even with both auxiliary bits observed. Suppose each reported winner subset on the primary batch omits a bit from each of two groups. Then the three instruments have identical reports. Every function assigning a single bit to each instrument merges two different optimal counts. This applies even if a sender knows the entire setting.

At $h=3$ read $u,v,q,s,t$ from low to high bit of a response word $w$. Bit $w$ of a support mask records whether the word occurs. The groups are $\{u,v\}$ and $\{q\}$. Every setting has 16 names.

| Support mask | Winning primary words $u+2v+4q$ | Best counts when opening with $u,v,q,s,t$ | Optimum |
| --- | --- | --- | ---: |
| `0x96969e07` | 0, 3 | 4, 4, 4, 2, 2 | 4 |
| `0x96699e07` | 5, 6 | 3, 3, 2, 2, 2 | 3 |
| `0x69699e07` | 4, 7 | 2, 2, 2, 2, 2 | 2 |

[The seed proof](BatchScalar.lean) checks all 28 shared distributions, including three four-test projections, the two winners per setting, and all forced and optimal counts. Sorting the words aligns every column except $u$.

For larger budgets [the construction](BatchInstrument.lean) splits $v$ or $q$ into two shares whose XOR equals its old reading. Each split doubles the population and adds one test and one purchase. [`split_value`](BatchParity.lean) uses the [adaptive parity lemma](../../formal/Lift.lean) to double the optimum, allowing arbitrary adaptive interleavings and early stops. For $L=2^{h-3}$, [`stage_facts`](BatchLift.lean) proves the exact counts $4L,3L,2L$ among $16L$ names. Each complete response word still occurs at most once.

The same induction checks the labeled cells of every setting. Their differences at fixed auxiliary bits are multiples of full parity. Hence every projection omitting a primary bit agrees. The winner sets have fixed parity in each group, so [the report proof](BatchObstruction.lean) reduces to `four_compatible`. The alignment lemma `common_names` gives a matching of the occupied words across settings that changes at most one column. In the split construction the order is the extra shares followed by $u,v,q$. Each group size $a\ge2,b\ge1$ occurs. For any omitted complementary pair one may name the coordinates in this order, placing two bits of the larger group in the $u,v$ positions. The theorem `uniform_obstruction` constructs such a pair whenever $r<\lfloor h/2\rfloor$. See also the [direct construction](../batchcheck/SCALAR.md).

This rules out a one-bit **local** clarification on that batch, because every other batch and all initial reports are fixed. It assumes that word lengths and positions are publicly determined. The three settings alone do not rule out a three-symbol scalar code.

### Scope

[`BatchSeeds.lean`](BatchSeeds.lean) separately verifies six settings with three purchases and six tests, including all opening counts and the equal reports in [`onebit.py`](../batchcheck/onebit.py) and [`threshold.py`](../batchcheck/threshold.py). These checks stop at the seeds. The general construction above covers the three scalar settings with two spare tests. This Lean proof does not establish the [maximum number of scalar values](../batchcheck/NARROW.md) under every width constraint, verify the Python implementation, or map a singleton back to a physical diagnosis. The Python decoder uses indices in a sorted list of alternatives, while the upper-bound proofs use equivalent sufficient codes.

## Verification

From the repository root run

~~~sh
sh tools/batchproof/check.sh
~~~

The script uses the [project pin](../../formal/lean-toolchain), Lean 4.36.0 with `leanexport`, `leanchecker` and `lean4lean`, plus Python 3.11 or newer. It compiles in a fresh scratch directory under `work/batch-lean24`. No additional proof packages are needed. A clean run takes several minutes on one CPU thread.

The [audit](audit.py) checks all seven acceptance contracts and [80 transitive axiom reports](axioms.txt), then compares them to the declaration inventory in the export. Only propositional extensionality, classical choice and quotient soundness occur as axioms. Both Lean's default kernel and the independent Lean4Lean implementation must accept that export. Four damaged report copies and [six false claims](Rejected.lean.in) must be rejected.

The Python controls can also run separately.

~~~sh
python -BS -m tools.batchproof.controls
~~~

They compare the Lean column masks with independently generated name lists, the decoder and the count-and-cost oracle. The [receipt](controls.json) includes all 114 ordered nonempty splits of two through six primary tests, plus all 65,536 tables on three bits with each count in $\{0,1,2,3\}$. For the scalar result the controls independently compare all 15 split orders through budget six with the direct group construction. Across their 45 settings they check all opening counts, 2,660 public projections, 455 shared winner projections and 237 decoder runs against the exact oracle. These are finite checks conducted within the same project.

For five additional [negative controls](mutations.py), run `python -BS -m tools.batchproof.mutations`. This command temporarily alters inputs inside one Python process. It requires rejection at the intended check for each changed support mask, opening count, parity target, name alignment and share assignment. The alignment error reverses the order of one name list while preserving every unordered response histogram.
