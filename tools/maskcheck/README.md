# How much does an informative measurement mask disclose?

At order six the guarded routing instrument goes from **144 to 250**
certified cases out of 272 when the experimenter learns which tests can
split the survivors. On the guarded balance instrument that information
leaves the optimum at **80 out of 528**. Disclosing the actual two branch
counts raises it to **130**.

The setting is a fair hidden bit. Within each setting, the name is
uniform over $N$ possibilities. Both tables are public and one measurement
changes. The reader knows the setting and credits exactly one surviving
complete response class, including a class of several names. It supplies
no intermediate feedback. Every unbought test remains legal.

| Access | What the controller sees before each decision |
| --- | --- |
| Raw | Purchased tests and their readings |
| Mask | Raw plus the set of unused tests with both outcomes possible in the true setting |
| Counts | Raw plus both survivor counts for every unused test in the true setting |
| Known | Raw plus the setting from the outset |

These checks concern optimal measurement selection. The reader interprets
the evidence after stopping. The differences between access levels measure
the value of information in this experiment. They give no estimate of
training gains.

## Reproduce

Use Python 3.11 or later from the repository root. A full run needs the
repository and the standard library. The standalone verification stages
work without importing ProbeFork. The final stage exercises the local
package on every selected name and both settings.

~~~sh
python -BS -m tools.maskcheck
python -BS -m tools.maskcheck --only controls --only tags
python -BS -m tools.maskcheck --only aliases --only mixture
python -BS -m tools.maskcheck --only finite --print
python -BS -m tools.maskcheck.narrow
python -BS -m tools.maskcheck.interior
~~~

The last two commands run a separate [small-table census](narrow.py),
check the narrower-width mixture formulas against [narrow.json](narrow.json)
and verify [a point with both gains positive](interior.py) on the larger
weighted frontier. The full region for $W>1$ beyond width $k+2$
remains open here.
The default command recomputes all six sections of [verified.json](verified.json).
Use `--only` to select sections and `--print` to emit the new JSON instead
of comparing it to the record. Progress messages go to standard error.
Even when selected on its own, `package` recomputes independent reference
values before loading the implementation.

| Section | Computation |
| --- | --- |
| `finite` | [Every fixed projection and exact adaptive optima](direct.py) for 36 cases |
| `controls` | Changes to assigned names, guard rows, multiplicity, timing and recurrence signs |
| `tags` | [Exact integer induction](tags.py) for unrestricted successes and minimum purchases |
| `mixture` | [The two boundary corrections](mixture.py) for the three context ranges |
| `aliases` | [Repeated responses and width checks](aliases.py), including guarded finite bases |
| `package` | [Public episode replay and implementation comparisons](package.py) |

See the [paper argument](../../paper/masks.tex), [width and class-size
proofs](WIDTH.md), [cost induction](TAIL.md) and the separate [Lean
verification of the inequalities](../feedbackbound/README.md). The
computations here use a second implementation within this project.
The family calculations are integer searches and mathematical reductions.
The Lean proofs have their own stated scope.

## Finite calculation

The [generator](__init__.py) writes response **rows** as integers with
payload coordinates first, followed by any flags, the context and the
changed detector $e$. In a printed string $ijs=100$ the first character
is the low bit, so this string denotes the integer one. A fixed batch is
a bit mask. The verifier groups complete words by their projection onto
the batch. It compares

- the full-word partition of names and all unchanged readings,
- the sorted pairs of survivor mass and number of classes at every batch,
- the names certified to their class by each batch, and
- the labeled projected counts through order $k$, stratified by class size.

It also finds the first order at which any labeled count differs.
The narrow $W=1$ example agrees at every order and records `null`.

The state of the independent search consists of the purchased positions
and their readings. At every state it tries stopping and every unused
test, including constants. A stop scores the number of surviving names in
each setting having exactly one surviving class. A purchase adds both
child scores and charges once for every surviving name. The maximization
is lexicographic in successes and **negative** purchases. The receipt
prints positive purchase totals. For the known value, sum A and B.

Labeled agreement through order $k$ justifies this shared state. Before
the first $k$ readings no mask or count can distinguish the settings.
A difference at depth $k$ allows separately optimized final actions.
Otherwise the last choice must be common. This reduction relies on the
deadline $k+1$. A later deadline would require remembering earlier
disclosures, as the [public generic controller](../../probefork/blind.py)
does.

### Negative controls

Swapping the two names of a fixed doubleton on one arm leaves the
complete multiset unchanged but changes who can be certified. Deleting
one guard singleton spoils the fixed profiles. Both changes are rejected.
Two candidate recurrences win every sampled comparison and lose later,
one on successes and one on cost. Both fail the tail proof.

Repeating the first balance word twice on both sides is a tempting
shortcut for a multiplicity-two witness. At order two the actual first
discrepancy moves to order four and counts give no gain at budget three.
In a second timing control, a mask that agrees at every live decision can
differ immediately after the last answer. The experiment stops before
that mask can inform an action.

## Mixing three context ranges

Let $t=k-1$. A context $a$ of $t$ bits and an index $p$ determine
$e_A=p\oplus\operatorname{parity}(a)$ and $e_B=1-e_A$. Both settings
use the payloads in the table. The last four columns give contributions
per context if the whole population uses that row. Scores $R,M,C$ refer
to raw, mask and counts, pooled across the two settings.

| Context weight | $p=0$ | $p=1$ | $N$ | $R$ | $M$ | $C$ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| At most $b$ | 100, 011, 010, 001 | 010, 101, 100, 001 | 8 | 2 | 2 | 4 |
| Above $b$, at most $d$ | 011, 001 | 101, 001 | 4 | 4 | 8 | 8 |
| Above $d$ | 011 | 101 | 2 | 4 | 4 | 4 |

For $t\ge2$ add the following corrections to the homogeneous sums,
where $U_j=\binom{t-1}{j}$ is zero outside its usual range.

| Thresholds | Extra $R$ | Extra $M$ | Extra $C$ |
| --- | ---: | ---: | ---: |
| $b<d$ | $6U_b+4U_d$ | $2U_b$ | 0 |
| $b=d$ | $8U_b$ | $8U_b$ | $6U_b$ |

The known success count equals $C$. An optimal tree may switch to
payload tests before identifying the complete context. This explains
why the table of homogeneous totals alone need not predict a mixture.

To justify the identity, pad a maximizing tree to its budget and reorder
the exchangeable context bits in their order of request. At least $t-2$
such bits occur on every path, so they can be read first. Each path
changes by a permutation preserving both laws. If a mandatory tag is
still needed at the final decision, all remaining positions are
exchangeable tags, so disclosure cannot change its value. Prepayment
preserves success and need not preserve minimum purchases.

A prepaid word of weight $q$ leaves two context bits, a known parity
adjustment to $e$, and thresholds $b-q,d-q$ clipped to $[-1,2]$. Exact
search over all ten threshold pairs here gives the corrections at
$t=2$. Summing those ten possible residual contributions with weights
$\binom{t-2}{q}$ gives the display by Pascal's identity. Distinct
thresholds that merge by clipping are both at an endpoint with zero
correction. The checker also compares this sum with the closed formula
for 3,266 threshold pairs over $2\le t\le24$.

For $b\ge5$ add $v=0$ on these sites. At contexts 0 and 1 add a fixed
doubleton at $ijs=000,v=0$ and one fixed $e=0$ name at $ijs=000,v=1$.
At context 2 add a fixed doubleton at $ijs=100,v=1$. The resulting
population precludes signed column permutations. Preload $k-6$ context
bits outside the first two. All nonzero prefixes remove the extra names.
On zero the remaining order-six population is homogeneous in the first
row. The direct guarded and core scores differ by $(8,16,16,2)$ in
$(N,R,M,C)$, giving the guard correction at every such order.

The additional search `high_tags` leaves the first action unrestricted.
It groups only by the number of high bits still unmeasured and the
number of positive high readings. It verifies exchangeability against
the explicit rows first. At $t=8,b=5,d=7$ this gives $N=1906$ and
$(R,M,C)=(732,788,1170)$ in 46,296 states.

The probabilities $x=(M-R)/(2N)$ and $y=(C-M)/(2N)$ fill the triangle
$x,y\ge0$, $x+4y\le1/2$ in the limit. Give the three rows respective
name fractions $8y,2x,1-2x-8y$. Context fractions are proportional to
these divided by $8,4,2$. Binomial quantiles approximate the two
cumulative fractions. Each boundary correction and each quantile
rounding error divided by $N$ vanishes as $O(t^{-1/2})$. Raising
thresholds to five when needed has vanishing effect as well.

## Implementation comparison

The replay uses the available actions, histories and actual messages
at every step. It reconstructs disclosures and certificates from the
independent rows, checks that the same public state always induces the
same action, and tallies all purchases including those on failed paths.
Across all four views there are 44,544 episodes on 39 cases. The sum
of distinct public states by case and view is 12,893. The order-seven reference controller pays
for a prescribed prefix. Its separate cost check uses the surcharges in
[TAIL.md](TAIL.md).

The design comparison checks 4,806 threshold pairs, verifies nearest
designs under squared error with exact rational targets, and compares
five pairs of explicit matrices after aligning column conventions. It
also re-executes all 18 names on both arms of the design with two
context bits and $(b,d)=(0,1)$ through each of the circuit and optical simulators.
