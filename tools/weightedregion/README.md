# What does each display buy?

A hidden instrument is A or B with equal probability. Each instrument
has $N$ equally likely names and a binary response table. A name is
resolved when all survivors have the same complete response word.
If several names share that word, the reader certifies the entire
class. The reader knows the setting. The controller learns it only
through the purchased readings and the available display.

The tables have identical labeled reading counts on every batch of
at most $k$ tests. The controller may buy $k+1$ distinct tests. Each
unused test remains legal. The display changes what the controller
knows before choosing its next test.

| Score | Information available to the controller |
| --- | --- |
| $R$ | Purchased readings only |
| $M$ | Readings and which unused tests can still give both answers |
| $C$ | Readings and the two branch counts for each unused test |
| $K$ | The setting from the start, used as a comparator |

In the receipts $K$ denotes the known-setting score. The proofs use
$K$ locally for a number of prefix slots. Scores count successful setting
and name pairs out of $2N$. Each
controller optimizes its own adaptive policy. Write
$x=(M-R)/(2N)$ and $y=(C-M)/(2N)$ for the two probability gains.

## The region and the remaining question

For a fixed integer class cap $W\ge2$, the **closure over orders** at
width $k+3$ is exactly

$$
 x,y\ge0,\qquad x+(1+3/W)y\le1/2.
$$

The [upper bound](../../paper/masks.tex) needs a cap in just one setting.
The [construction](REGION.md) has maximum class size $W$ on both.
It changes only one detector by name and preserves the full partition
of names into classes. For every fixed batch the two settings have
the same sorted profiles of complete class sizes in the reading cells.
No permutation and independent complementation of columns relates the
two response multisets.

**Matching profiles can hide a change in who is resolved.** The
[four-batch variant](FOUR.md) has exactly four batches where the set of
certified names changes. Two of them are within budget. For example,
at $k=10$, $W=3$, the variant has $N=2{,}284$ and 8,192 fixed batches.
One within-budget batch changes the status of 882 names. The optimized
scores are $R=3{,}184$, $M=3{,}198$, $C=3{,}444$, $K=3{,}528$.

The full region with identical **named** certifications on every fixed
batch remains open for unrestricted adaptive prefixes. The following
results require caps in both settings.

* [Fixed prefixes](PREFIX.md) give a quantitative restriction. Let
  $C_0$ be the count optimum with the first $k$ tests fixed in advance.
  If only one detector changes by name, every fixed batch agrees by
  name, and $C-C_0=o(N)$, then no limiting point on the sloping boundary
  has $0<y<W/[32\max(2W,W+3)]$. A point in that interval would require
  a positive asymptotic advantage from choosing earlier tests adaptively.
* [Shared signed histograms](NAMED.md) cannot combine asymptotically
  pure endpoints under the stated named condition. This includes a
  class of threshold mixtures with growing internal order and width.
* [Fixed extra width](COMPRESSION.md) gives a finite collection of
  necessary segments for the adaptive case when $W\ge3$. A converse
  has not been established.

For the narrower width $k+2$ and the distinction between raw readings
and informative masks, see the [width comparison](../maskcheck/WIDTH.md)
and [mask experiment](../maskcheck/README.md).

## Reproduce the checks

Run from the repository root with Python 3.11 or later. The first
command needs only the standard library. The second adds an independent
C++17 implementation, using a temporary executable. The last command
prints a single verified receipt. Keep assertions enabled.

~~~sh
python3 -BS -m tools.weightedregion
python3 -BS -m tools.weightedregion --cpp
python3 -BS -m tools.weightedregion --only four --print
~~~

The runner compares each output with its tracked receipt. A mismatch
returns a nonzero status and a diff. Use `--only` followed by one or
more section names to limit the checks.

| Section | Calculation | Receipt |
| --- | --- | --- |
| [frontier](frontier.py) | Recursive optimization at 128 inputs, including four $k=6$ comparisons against a prepaid prefix | [Scores and controls](receipts/frontier.json) |
| [projection](projection.py) | Exact counts of names changing status in the five-batch construction | [Disagreements](receipts/projection.json) |
| [four](four.py) | All fixed projections of the $k=10,W=3$ variant after verified symmetry reduction | [Disagreements](receipts/four.json) |
| [named](named.py) | Signed support configurations, extra raw successes and selector identities | [Local checks](receipts/named.json) |
| [degree4](degree4.py) | Direct evaluation of the fourth-degree witness from the in-project review | [Case counts](receipts/degree4.json) |
| [prefix](prefix.py) | Separate bit-mask enumeration of the witness zero sets, including small and asymmetric cases | [Comparison](receipts/prefix.json) |
| [cube](cube.cpp) | Independent bottom-up C++17 optimization on 696 narrower cases and 44 wider cases | [Exact scores](receipts/cube.txt) |

The Python construction labels the two $Y$ polarities as `A` and `B`
in its layout strings. Each letter represents one possible ordinary
context weight. In the projection receipts the payload masks have bits
$i=1,j=2,s=4$. Each listed batch includes all context tests. The C++
code uses a different internal bit order and prints pooled scores.
The compact line `narrow=696` records the number of checked narrower
instances. The next 40 rows use the five-batch construction and the
last four use the four-batch variant.

These are finite checks performed within this project. The arguments
for all orders are in the linked notes. The new lower bounds and
obstructions have not been mechanized.
