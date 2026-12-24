# How small can an irrelevant intervention be?

Two upgraded menus differ in one binary test. Each makes all rows distinct, resolving at least one old tie. Assume the same uniform prior, identical labelled answer frequencies on every subset of size at most $B$, and identical multisets of cell sizes on every indexed batch. Each fixed adaptive decision tree through depth $B$ therefore has **exactly the same count** on both arms. Every leaf corresponds to a labelled subset, and precisely the size-one leaves succeed.

A policy can still lose certificates when it reads the entire menu and chooses a different tree. How small can such a pair be?

**Proposition.** For $B\ge3$, a difference in total certification under a policy invariant to row permutations and test polarity requires at least $2^B+4$ rows and $B+2$ tests. Both minima hold simultaneously for a single rule that scores actions separately. The rule needs only the supplied balance, mass, Hamming-distance and horizon features. The statement concerns the ideal binary model. The trained encoder itself is limited to 24 rows and 25 tests.

## Lower bound

Old classes are singletons or doubletons. Each doubleton contributes both upgrade answers in both arms. Call an old singleton changed if its upgrade bit differs. There must be both a changed and an unchanged singleton. Otherwise a global flip of the last bit if needed, followed by row permutations within old pairs, relates the arms.

Take a smallest labelled projection with different counts, of size $r\ge B+1$. Its signed count difference sums to zero along every axis. It therefore alternates between $d$ and $-d$ by parity, for some positive integer $d$. The positive cells require at least $d2^{r-1}$ changed singletons. There is also an unchanged singleton and at least one old doubleton. Thus $N\ge2^B+3$. The old menu needs at least $2^B+2$ distinct words, giving the stated width bound.

To see that $N$ is even, let $h_x$ be the common minimum of the two counts in projected cell $x$. Each parity has $d$ additional rows per cell on one arm. Equality of profiles, including padded empty cells, gives

$$
(z^d-1)\left(\sum_{x\ \mathrm{even}}z^{h_x}-\sum_{x\ \mathrm{odd}}z^{h_x}\right)=0.
$$

Hence the total common mass is even. This uses the same parity argument as the [row bound](../../paper/proofs.tex) for different optimal values. Here the values agree. The lower bound is on sensitivity of a policy to the representation.

## Matching construction

Use $B-1$ prefix bits encoding $p$, old bits $u,v$ and the upgrade $e$. Each of the following four types has the stated multiplicity.

| Old bits $(u,v)$ | Prefixes | Left $e$ | Right $e$ |
|---|---|---|---|
| $(0,0)$ | Every $p$ | Parity of $p$ | Opposite |
| $(1,0)$ | Every $p$ | Opposite parity | Parity of $p$ |
| $(1,1)$ | 0 and 1 | 0 | 0 |
| $(0,1)$ | 2 twice | 0 and 1 | 0 and 1 |

If $e$ is observed while a prefix bit is omitted, flip the omitted bit on the first two types. This matches labelled counts. If all prefix bits and $e$ are included, no other bit fits within budget and the changed rows give both upgrade labels at each prefix. For larger subsets swap prefixes 0 and 1 and invert $e$ at every other prefix. This preserves the indexed profile because the doubled old word contributes both readings.

## A pointwise witness

For each splitting action write $q=x_0/(x_0+x_1)$ for the fraction of surviving rows on the smaller side. Let $p_1=x_{22}$ be the fraction of pairs of distinct words differing in exactly one bit on that side, taking zero if no pair exists. Equal masses use the encoder's branch order. With $h$ purchases left, maximize

$$
\begin{cases}
-\left|q-2^{h-1}/(2^h+4)\right| & h\ge4,\\
q-p_1 & h=3,2,\\
-q & h=1.
\end{cases}
$$

At $h\ge4$ in the constructed family, precisely the higher prefix bits, starting at bit 2, attain score zero. Their smaller side contains $2^{h-1}$ rows. Other tests have minority sizes $2^{h-1}+1$, $2^{h-1}+2$ or 4. Answer zero gives the same construction one level smaller. Answer one leaves the complete independent words of the remaining prefix bits and $u$, plus one parity check and constants. Any further splitting test halves that set, so all its rows succeed.

It remains to check twelve rows with three purchases left. The following integers give 60 times the opening scores in order $p_0,p_1,u,v,e$ and the counts after each opening with the stated rule continuing. Every tie produces the same count.

| Arm | Scores × 60 | Conditional counts | Achieved |
|---|---|---|---:|
| Left | 19, 22, 22, 0, 19 | 5, 6, 6, 2, 5 | 6 |
| Right | 25, 22, 22, 0, 25 | 4, 6, 6, 2, 4 | 4 |

Thus the two counts are $N-6$ and $N-8$. The [rational checker](null.py) verifies the calculation through budget seven, [including ties](evidence/null-proof.json).

## Saved policies

We screened small binary codes for the four types above, then evaluated all archived policies on the retained examples. The selected codes use two or three bits. The [recorded direct witnesses](evidence/null.json) allow arbitrary priorities and individual logit perturbations of up to 0.001.

| Budget | Rows | Width | Checkpoint | Direct left → right |
|---|---:|---:|---|---:|
| 3 | 12 | 6 | `grid:179` | 4 → 6 |
| 4 | 20 | 6 | `grid:239` | 13 → 12 |
| 4 | 20 | 7 | `smol:191` | 14 → 12 |

The budget-four grid example attains both lower bounds. We make no claim of simultaneous attainment by a trained policy at budget three. [Every retained model result](evidence/null.csv) is available, including the five-test pair. These deliberate stress cases are separate from [the main-shape examples](twins.md).

```sh
python -B -S -m tools.suffix.null --proof
python -B -m tools.suffix.null --weights --verilog
```
