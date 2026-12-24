# Independent verification of threshold mixtures

Run from the repository root with Python 3.11 or later. The script uses the
standard library and the released order-three row generator. Running it by
file path avoids importing the primary mixture package.

```sh
PYTHONPATH=. python -BS tools/mixture/crosscheck.py
```

To compare the computed counts with the saved cases, append
`--compare tools/mixture/checked.json`. The comparison runs after the
independent calculation.

## Reduction to three tags

Suppose a binary table has six permanent tests and $t$ tags, and permuting
the tag positions preserves its multiset of complete words. At budget
$t+3$ an optimum can begin with any prescribed $t-3$ distinct tags when
$t\ge3$.

To prove this, pad every path to $t+3$ distinct purchases. A certified
name remains certified and exactly three positions remain unqueried.
Thus every path uses at least $t-3$ tags. Replace the tag purchases in
the tree by the first, second, and subsequent tags of a fixed order.
Each original leaf and its new counterpart have the same count because
the ordered tag constraints at that leaf are related by a permutation.
The permutation may depend on the leaf. Now purchase the common first
$t-3$ tags at the start and provide their answers to this tree as it
asks for them. Every path would have used those answers, so the budget
and count are preserved.

In the example the permanent tests are five ordinary bits and the masked
distinguished reading. If the initial tag answers have $q$ ones, their
known parity can be removed from that reading. The resulting table has
three tags, budget six and threshold $b-q$. Denote its vector of
population and optimal counts by $F(b-q)$. For every $t\ge3$ the vector
for the full problem is exactly

$$
\sum_{q=0}^{t-3}\binom{t-3}{q} F(b-q).
$$

The controller can choose an optimal continuation at each initial
transcript. The coefficient counts the distinct ordered transcripts.

More generally, for a seed of width $m_0$ at budget $k_0+1$, let
$d=m_0-k_0-1\ge0$. For any $t\ge d$ the same argument reduces the
problem to $d$ remaining tags at budget $m_0$. Only $d+3$ local tables
are needed, covering the thresholds $0,\dots,d$ and the two pure cases.

## Finite calculation

The larger seed is decoded from the seven column masks of the 30-row
ratio example in [the paper](../../paper/first-horizon.tex). The smaller
seed retains its four changed singletons and adds a changed doubleton at
ordinary site zero. The boundary retains the common singletons and puts
an unchanged doubleton at each unchanged singleton site of either seed.
The distance-one version adds changed doubletons at all sites of distance
one from the common singletons. The union version takes changed doubletons
from both seeds, omitting sites already assigned unchanged doubletons.

The script expands each of the following tables explicitly. It evaluates
each arm by maximizing the sum of child optima over all informative tests
on the remaining names. A lone name counts as one, and a larger cell at
zero budget counts as zero. With at least $n-1$ remaining purchases all
$n$ distinct names can be resolved by repeatedly taking informative
splits. No tag symmetry is used in this search.

| Local threshold | Distance-one $(N,V_A,V_B)$ | Union $(N,V_A,V_B)$ |
| --- | --- | --- |
| $\le -1$ | (48, 48, 48) | (48, 48, 48) |
| 0 | (74, 50, 50) | (64, 50, 50) |
| 1 | (150, 40, 40) | (120, 45, 44) |
| 2 | (222, 25, 25) | (192, 29, 25) |
| 3 | (242, 20, 18) | (232, 18, 11) |
| $\ge4$ | (240, 16, 8) | (240, 16, 8) |

For $t=32$, $b=16$ and budget 35, the finite sum gives

| Boundary | Population | A optimum | B optimum |
| --- | ---: | ---: | ---: |
| Distance-one | 85,724,536,788 | 17,664,611,434 | 16,544,781,356 |
| Union | 79,713,732,888 | 18,226,912,444 | 16,379,968,991 |

A consequence for this **specific seed pair and union boundary** is the
exact identity $V_A-V_B=\sum_{w<b}\binom tw$. The differences in the
union column are $0,0,1,4,7,8$, exactly the numbers of three-bit tags
below each local threshold. The sum above therefore counts the full
tags below $b$. The script checks $t=0,1,2$ separately and compares the
reduction to explicit four-tag search at every threshold. The
distance-one column shows that the identity depends on the boundary.

## Additional checks

Two further pairs exercise conflicts between a changed doubleton in
one seed and an unchanged singleton in the other. One uses a small
constructed pair and the other uses the released 54-row highstarts
seed. Direct switching on a single tag without an intervening boundary
breaks the agreement of identified names on four and twelve batches
respectively. The other fixed matches survive this negative control.

The script checks 15 guarded mixtures from these pairs. Alongside the
two boundary rules above it tests filling the entire ordinary cube with
doubletons outside the common singleton set, with changed doubletons
exactly at distance one. It checks the named and profile matches for
every batch and labeled counts through the required order. Omitting
the distinguished test gives identical readings by name. For the other
batches it directly counts projected words. The script also computes
both optima and checks the lower bound from reading the tags first and
the upper bound obtained by discarding weights within two of the
threshold. This last bound can be vacuous at small orders.

Finally, for each distinct underlying word of the aligned highstarts
pair, separately by arm, it tests the ordered tape of the first $t$
share answers at $t=5,8$. Four schedules cover reading the distinguished
test first, leaving it unread, adaptive ordering and early stopping
with deterministic padding. Across 129,024 evaluations it verifies
bijection for each fixed word and schedule, the weight displacement of
at most one, and recovery of the last share by parity. These examples
exercise the tape construction. The general interpolation claim
requires the proof in [the paper](../../paper/mixture.tex).
