# When can the last display save the maximum number of cases?

Fix a nonnegative integer $k$, put $K=2^k$, and allow $k+1$ binary measurements. The two public tables have $m$ tests and $N$ equally weighted names each. They agree on labeled reading counts through order $k$. The setting is hidden. As in the [feedback model](README.md), the reader knows the setting at submission. Resolving an entire class of identical complete words earns credit for every name in it. Write $R,M,C,A$ for pooled optima under raw readings, an informative mask, exact conditional counts and a known setting. Let $W\ge 1$ be an integer upper bound on all class sizes in at least one setting.

**Theorem.** The maximum allowed difference $C-M=WK$ is attainable at the specified width and population exactly when

$$
 m\ \ge\ k+3,\qquad (W+3)K\ \le\ N\ \le\ WK(1+2^{m-k-1}).
$$

The witnesses have largest class size exactly $W$ in both settings. At every $k\ge 1$ a **single changed test** suffices. The construction allows the same set of names to receive different diagnoses on a fixed batch. It imposes no matching of profiles above order $k$ and no condition excluding signed relabelings of tests.

For fixed $N\ge(W+3)K$ the minimum width is therefore

$$
k+1+\max\left(2,\left\lceil\log_2\left(\frac{N}{WK}-1\right)\right\rceil\right).
$$

For example, at $k=3,W=1$ the minimum width is six for every population from 32 through 40. At 41 names it rises to seven. The largest possible difference in pooled counts is eight throughout. Divide by $2N$ for the probability gain.

The [Lean proofs](README.md#integer-refinement) establish the upper bound on the gain and the necessary lower bound on $N$. The width argument and constructions below are mathematical proofs with [executable finite checks](capacity.py). They are outside the Lean formalization.

## Necessity

At most $K$ histories can reach the last purchase of a count-optimal policy. Up to that point the displays carry no new information by the labeled agreement. Follow the same prefix with a mask, optimizing the final action in each cell. The loss in each cell is at most $W$ by the [one-cell argument](README.md#crediting-an-entire-indistinguishable-class). A gain of $WK$ requires all $K$ cells to be occupied and every local loss to equal $W$.

In each cell the masks agree, since a difference would disclose the setting. Copy a splitting test optimal for the unrestricted setting. On the capped setting this splitter must lose $W$ relative to the best choice there. With at most three remaining classes every splitter resolves at least one class, so this loss is impossible. With four or more, any positive final reward comes from isolating one class. Thus some test isolates a class of size $W$ and leaves at least three other classes. In particular $m-k\ge 3$.

The remaining $m-k-1$ bits index at most $2^{m-k-1}$ classes in that test's opposite branch. Each has size at most $W$. Both settings have the same cell size, which consequently lies between $W+3$ and $W(1+2^{m-k-1})$. Summing gives the claimed range.

## Common design

Use $k$ visible context bits $c$, the corresponding parity $p$, and the payload tests specified below. A word is the concatenation of its context and payload. Different complete words are different classes, even when the payload is the same. Multiplicity counts names. The formulas construct the minimum width. Additional constant tests can pad any larger width without changing a value.

Across all three ranges the difference between the two payload multisets at context $c$ equals $(-1)^p$ times a fixed signed multiset. Projecting away **any one** context bit cancels every difference, even if all payload bits are retained. Together with equal sizes within each context this proves the required labeled agreement.

For $k\ge1$ match the names by the projection omitting context bit zero. These projected multisets agree, so pair coincident complete words first and then pair the remaining equal projections. Only bit zero can now differ. This common indexing preserves the scores and all displays, which depend on multiplicities of surviving words. At $k=0$ we use the two payload tables directly.

Each payload test takes both values at every fixed context in both settings. Consequently the informative masks agree after every legal history of length at most $k$. To see this, inspect one additional test. If the extended design misses any context bit, even its full labeled counts agree. If it contains all context bits and one payload bit, every reading of that design is possible in both settings. This proves $R=M$.

After buying all context bits the count display distinguishes the settings, and a single remaining purchase can resolve a class of size $W$ on each side. A raw policy can attain $WK$ by optimizing for one setting. We show that a common tree scores at most $WK$. This argument also bounds each separate optimum by $WK$, since a single-setting tree can be deployed on both sides. Thus every example has

$$
R=M=WK,\qquad C=A=2WK.
$$

### A rule for three payload bits

The first two constructions have three payload tests. It suffices to check these properties, where an eligible bit value is fixed for each test and can differ between tests.

1. With all context bits measured and one payload test, at most one class on one setting succeeds. Success requires the eligible answer to that test.
2. With exactly one context bit missing and two payload tests measured, success requires the eligible answer to **both** tests. At most one class per setting succeeds at that joint reading.
3. With two or more context bits missing, even observing the whole payload yields no success.

Here is why this controls adaptive orderings. A common policy may be padded to full budget, since extra information preserves an existing certification. Suppose it buys its first payload test with $j$ context bits still unread. Only the eligible child can contribute. The remaining allowance is $j$ measurements. If it completes the context, at most $W$ names succeed per leaf. At a later decision with $h$ context bits unread, switching to a second payload test leaves only one eligible child with $h-1$ purchases, hence at most $2W\cdot 2^{h-1}=W2^h$ successes. Induction over intervening context choices gives at most $W2^j$ in the subtree. Summing over the disjoint initial context cells gives $WK$.

When checking these properties, occurrences of a payload word in two different contexts count as different classes. Copies at the same context count as just one class, worth their multiplicity.

## Range I. From $(W+3)K$ through $(2W+2)K$

At even parity use the first line in setting A and the second in setting B. At odd parity interchange them.

| Payloads in order | Multiplicities |
| --- | --- |
| 100, 010, 011, 001 | $W,1,1,1+e_c$ |
| 110, 101, 000, 001 | $W,1,1,1+e_c$ |

Choose integers $0\le e_c\le W-1$ with the required total surplus $N-(W+3)K$. The optional copies are common to both settings. The first payload test has $W$ or $W+1$ positive readings, so the display distinguishes the settings. In the first line that test isolates the first word. In the second line the second test isolates the first word.

All eligible answers are one. With a fixed context the third test resolves nothing. Across a pair of contexts differing in one bit the two lines occur once each in either setting. On any pair of payload tests, only the joint reading 11 occurs in a single context–word class. With two or more context bits omitted every payload word recurs at least twice. This verifies the rule above.

## Range II. From $(2W+2)K$ through $5WK$

Write a payload word as the integer $x+2q+4r$ for bits $x,q,r$. Take the indicated common words at each context and add one more class of size $D$. Its code is 2 for even parity on A or odd parity on B, and 4 otherwise. Thus changing setting exchanges codes 2 and 4 with opposite signs at neighboring contexts.

| Common part | Codes | Class sizes |
| --- | --- | --- |
| Regular | 0, 3, 5, optionally 1 | $u_c,W,W,e_c$ |
| Alternative | 0, 1, 7 | $W,W,W$ |

At all contexts one of $q,r$ has exactly $W$ positive readings and isolates a class. The other has $W+D$ positive readings and isolates none. The first bit $x$ never isolates a class within a context. The eligible values of $(x,q,r)$ are $(0,1,1)$.

**Up to $4WK$.** Use the regular part everywhere with $e_c=0$. Vary $D$ from 1 through $W$, using the same value throughout, and choose $1\le u_c\le W$ independently. For fixed $D$ the total covers every integer between $(2W+D+1)K$ and $(3W+D)K$. These ranges overlap for $W\ge2$. For $W=1$ there is a single population.

**Above $4WK$.** Put $D=u_c=W$ and let $E=N-4WK$. Give copies of code 1 to odd-parity contexts first, up to $W$ per context. If $E\le W\lfloor K/2\rfloor$, use the alternative common part at every even-parity context, and the regular part at odd parity. Otherwise use the regular part everywhere, with code 1 present at every odd-parity context, and distribute the remaining copies at even parity. This also works for $k=0$, when there are no odd-parity contexts.

To check a missing context bit, inspect any adjacent pair of contexts. They have two regular parts or an alternative part and a regular part. The only joint readings that can occur in a single context–word class are shown below. A dash means no such reading.

| Common parts | $(x,q)$ | $(x,r)$ | $(q,r)$ |
| --- | --- | --- | --- |
| Regular, regular | 01 | 01 | — |
| Alternative, regular | 01 | 01 | 11 |

With at least two unknown context bits, every occurring word appears at least twice. Codes 2 and 4 occur on their respective parity halves. Codes 3 and 5 occur at least on all odd-parity contexts, and 7, when present, occurs at every even-parity context. Code 0 is universal. Code 1 is absent or present on at least an entire parity half. This is why the two common parts and the order of adding copies matter.

## Range III. Above $5WK$

Let $t=\lceil N/(WK)\rceil-1\ge5$, $d=\lceil\log_2 t\rceil$, $a=\lfloor t/2\rfloor$, $b=\lfloor(t-1)/2\rfloor$ and $H=2^{d-1}-1$. Use two bits $q,r$ and a label $z$ of $d-1$ bits. Start each context with these triples.

| $(q,r)$ | Labels $z$ | Multiplicity per label |
| --- | --- | ---: |
| 00 | 0 | $W$ |
| 10 | $0,\ldots,a-2$ and $H$ | $W$ |
| 11 | $1,\ldots,b-1$ and $H$ | $W$ |
| 11 | 0 | $e_c$ |

Here $1+a+b=t$, $a,b\ge2$, and $b\le H$. The last label was reserved. Choose $0\le e_c\le W$ with sum $N-tWK$. In A flip both $q,r$ by the context parity. In B additionally exchange the two bits. Only the 10 group contributes to the difference between the settings.

At fixed context exactly one of the two leading tests isolates the 00 class of size $W$. In the other test at least two classes lie on each side. The counts distinguish the settings since the two leading tests disagree on all $aW$ names from the 10 group, always in the same direction. Every label bit is one on the two labels $H$ and zero on the 00 class and the 10 group’s zero label. No label test isolates a class.

A path missing any context bit cannot identify an optional 11 word, since it agrees with a 00 word at the opposite parity on the measured coordinates. With at least two missing bits, every base word also has a same-parity alternative. With exactly one missing bit the policy can buy at most two payload tests. If both leading tests are observed, the 10 group still has at least two possibilities, and the 00 and 11 groups coincide under a parity change. If one leading bit and one label bit are observed, at least two base labels or groups have that label bit, and for each the free parity can realize the observed leading bit. With neither leading bit measured, parity is free. Thus only paths completing the context can succeed. At most one payload test remains, and it can earn at most $W$ pooled successes per context.

This proves sufficiency in every range. The width is $k+3$ in the first two and $k+1+d$ in the last.

## Reproduce the finite checks

```sh
python3 -BS -m tools.feedbackbound.capacity --case 3 1 41
python3 -BS -m tools.feedbackbound.capacity
```

The first command prints the four exact scores for one pair. The second regenerates [the finite grid](capacity.json) and checks it. Use `--print` to emit fresh JSON. [`capacity.py`](capacity.py) also exports `width(k,w,n)` for exact integer arithmetic at large sizes and `pair(k,w,n)` to build an explicit small instance.

For 156 populations the checker verifies class sizes, the one-column alignment for $k\ge1$, every labeled history through order $k$, every last-decision mask, and the count strategy following the context measurements. It separately optimizes common trees using lists of complete words and compares against all four optima from the packaged planner. It samples boundaries and their neighbors at orders 0 through 3 and class limits 1, 2 and 5. The proof above gives the all-size result.

A negative control starts with the eight-name example at $k=W=1$ and adds an identical ninth name to both settings with a new bit marking only that name. The new test destroys the gain. The four optima become $4,4,4,4$. The width-minimal nine-name construction above retains $2,2,4,4$.
