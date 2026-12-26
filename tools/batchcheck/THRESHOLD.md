# The sharp reading order for a single clarification bit

Let $h\ge3$ denote the budget, $m\ge h$ the number of tests and $0\le r\le h-1$. Give the labeled counts on every $(h-1)$-subset. For each $h$-set $J$ give the number of its winners in each reading cell on every $r$-subset of $J$. A winner is the unique name displaying its pattern on $J$. The number of winners in a cell is a count, with no name or link between the reports of different batches. The response words are distinct and the prior is uniform.

**Theorem.** The following number of binary answers per batch is sufficient to reconstruct the optimal count, minimum expenditure and every forced opening, and to choose the next action throughout an actual trajectory.

| Winner readings reported | Maximum number of further bits on that batch |
| --- | ---: |
| $0\le r<\lfloor h/2\rfloor$ | 2 |
| $\lfloor h/2\rfloor\le r\le h-2$ | 1 |
| $r=h-1$ | 0 |

These bounds concern a local code. Each extra answer is a fixed function of the batch's own count table and the initial reports. More precisely, the lower examples in each positive range agree on all reports, and all but **one** of their $h$-batch count tables are identical. Even distinguishing the optimal scalar counts requires at least the displayed number of additional bits in total on these alternatives, for fixed-length or prefix-free messages. This is not a lower bound proportional to the number of ambiguous batches in one instrument.

## Upper bounds

For a single $h$-batch let $n$ be its counts, $f=1_{\{n=1\}}$, $F=\sum f$ and $\chi(z)=(-1)^{\sum z_i}$. The face sums specify a one-dimensional family of integer solutions $n_d=n_0+d\chi$ with $d$ in an integer interval. Different completions have disjoint singleton supports. If $F=0$, their indicators all agree. If $F>0$, a singleton can occur only at a shift within one unit of an endpoint. In every case at most four singleton indicators remain.

Suppose $r\ge\lfloor h/2\rfloor$ and three distinct completions $L,M,H$ in increasing order of shift all have $F>0$. The gaps are integral. Since the extreme shifts differ by at least two, all $L$ singletons are at even patterns and all $H$ singletons at odd patterns. Therefore
$$
 f_L+f_H=\chi(f_L-f_H).
$$
The difference $f_L-f_H$ is orthogonal to every parity on at most $r$ tests by the matched reports. Multiplying by $\chi$ complements each parity's index set. The right side therefore has degree at most $h-r-1\le r$. The sum $f_L+f_H$ has the same inner product with $f_L$ and $f_M$. Those products are $F$ and zero by disjointness, an impossibility. This argument even works with any downward-closed family of winners' index sets containing at least one member of every pair of complementary subsets.

The device and controller sort the feasible singleton patterns by shift. Supplying their index restores every final action yield on a history of $h-1$ purchases. At $r=h-1$ those yields have already been given. Earlier counts are obtained by projection, and earlier choices by summing child values and maximizing lexicographically in successes and negative expenditure. The row name itself still needs a separate reader.

The exceptional cardinality test involving exactly $2^{h-2}$ winners uses the stronger hypothesis $r=h-2$. The argument above establishes a bound on the number of completions without deriving that cardinality restriction at weaker orders.

## Four settings with three extra tests

The [minimal width proof](SCALAR.md) realizes three different scalar values with $h+2$ tests. This second example provides four settings using three extra tests and appears on the common grating.

Use $h$ primary tests split into two nonempty sets $A,B$, of sizes $\lceil h/2\rceil$ and $\lfloor h/2\rfloor$, and three auxiliary tests. Write $a,b$ for the two primary parities. The four settings use $d=0,1,4,5$. Assign the three auxiliary tests as follows for each primary word $x$.

* Take labels $(5,7,4,2,6)$ in that order. When $a=b$, include the first $d$. When $a\ne b$, include the remaining $5-d$.
* If $a=1$, include one additional label. Let $u$ be the first bit of $A$, $v$ the parity of the remaining bits of $A$. Use label 3 when $(u,v,b)=(1,0,0)$, label 0 when $(u,v,b)=(0,1,0)$, and label 1 when $b=1$.

All complete words are distinct. The number of names is $6\cdot2^{h-1}$. Index the first five label groups by the label and all primary bits except one designated bit $e\in B$. Parity determines that last bit in each setting. The additional rows have unchanged names and readings throughout. **Only $e$ changes by name.**

Project away any primary index. The resulting labeled counts on all remaining tests are identical in every setting, since the first five label groups each contain exactly one completion of every remaining primary pattern. Hence the only $h$-batch whose counts can differ is the batch of all primary tests. Its counts are
$$
  a+d\,1_{\{a=b\}}+(5-d)\,1_{\{a\ne b\}}.
$$
In increasing order of $d$ the winning pairs $(a,b)$ are $(1,1),(0,0),(0,1),(1,0)$. These four winner sets are disjoint and each is uniform on every subset of fewer than $\lfloor h/2\rfloor$ primary tests. All the specified reports agree. The construction allows changes to named flags and to the profile of the primary $h$-batch.

At $h=3$ the forced counts from explicit enumeration, with primary tests $u,v,b$ followed by the label bits least significant first, are

| $d$ | Forced vector | Optimal count |
| --- | --- | ---: |
| 0 | 4 4 3 2 2 2 | 4 |
| 1 | 2 2 2 2 2 2 | 2 |
| 4 | 2 2 3 2 2 2 | 3 |
| 5 | 4 4 2 2 2 2 | 4 |

For larger $h$ replace $v$ and $b$ by parity shares. This is exactly the stated construction. The optimum scales by $2^{h-3}$. For attainment read all but one share of each group and simulate the base policy. For an upper bound, every successful path must have read all but at most one share in each group, since flipping two unobserved shares preserves the base row and changes the full name. Simulate the first $s-1$ requested shares in a group of size $s$ from a uniform fixed tape of that length. Pay one original query on the last share, which is determined by the tape and the original answer. An adaptive request order causes no bias because every strict subset is uniform conditional on the original row. At most three paid queries can occur on a successful path. Truncate other paths at that limit. A lifted success forces a base singleton since any other compatible base row has at least one compatible lifted extension. Average over tapes. Thus the common report has at least three different optimal scalar counts for every budget, requiring two bits.

## The lower bound of one bit at the same width

For $\lfloor h/2\rfloor\le r\le h-2$ use the [six-test value example](onebit.py) with 26 names. In the seed, the only changed count table on three tests is on $J=(3,4,5)$, counting positions from zero. The changed singleton sites on the five ordinary tests are $7,15,23,31$. Their first three bits are constant and their last two bits range over a square with alternating signs of the change in test 5. Every doubleton contributes equally to both counts. Therefore every projection missing any of the three designated bits is identical, even when all other tests are used.

The winning patterns in the coordinate order shown are $100,111$ on A and $101,110$ on B. The forced counts, from trying all complete trees on the six tests, are $(2,2,2,2,2,2)$ and $(2,2,2,2,3,3)$. Replace test 5 by $h-2$ parity shares and raise the budget to $h$. The tape argument gives the two optimal counts $2^{h-3}(2,3)$. Only the batch consisting of tests 3 and 4 and all shares can have differing counts. The fixed identities and profiles continue to match. Indeed, a batch missing two shares identifies no one, a batch missing one has one extension per compatible seed row, and a batch using every share recovers the respective seed split. The stronger [seven-test example](../bindingcheck/README.md) gives the distinction even when the flag vector of every affordable and unaffordable batch is grouped with the $h-2$ readings, at width $h+4$.

## What if only selected subsets are reported?

Let $\mathcal D$ be the downward closure of the reported winner subsets within a batch $J$, including the empty set. A single extra bit is universally sufficient on that batch if
$$
 S\in\mathcal D\quad\text{or}\quad J\setminus S\in\mathcal D
 \qquad\text{for every }S\subseteq J.
$$
The sufficiency argument above applies coefficient by coefficient. The complement of every missing parity belongs to the observed family, so $f_L+f_H$ lies in the span of observed parities.

This condition is sharp even for the **global optimal count**. Suppose the condition fails for $J$, and report even full counts on all other $h$-batches. Take an omitted complementary pair $A,B$ within $J$, labeling the larger part $A$. Both are nonempty and $|A|\ge2$ since $h\ge3$. No reported subset of $J$ can contain either whole group. Substitute these exact groups for the balanced choice in the width-$h+3$ example. The two seed bits $v,b$ now have respectively $|A|-1$ and $|B|$ parity shares, both nonzero counts. Every reported subset sees the same uniform winner projections across all four settings. Indeed it leaves at least one bit free within each of $A,B$. Every nonprimary batch has the same counts. The tape argument gives exactly the same scaled optima $2^{h-3}(4,2,3,4)$ whatever the split sizes. Thus two bits on $J$ remain necessary in the local code. The [narrower construction](SCALAR.md) achieves the same message requirement using only two auxiliary tests.

There is also an exact criterion for **zero** extra bits. Reporting every $(h-1)$-subset of $J$ suffices to compute final yields. To see necessity use the six-test example above. Projecting out the second or last bit of the distinguished triple gives identical winner histograms. Only omitting the first position distinguishes them. After the parity lift this remains true. Test 3 reads one, together with one specified parity of test 4 and all shares. Omitting any of the latter positions produces equal winner counts. Relabel test 3 so that the remaining positions form any omitted $(h-1)$-subset. The two global optimal counts still differ.

Thus for any downward-closed family the complete criterion is zero if all codimension-one subsets are present, one if some are missing but the complementary-pair criterion holds, and two otherwise. Necessity is in the worst case over instruments. Every lower bound is attained at width $h+2$. See [the width table](WIDTH.md) for narrower instruments.

At a cap of $r=\lfloor h/2\rfloor$, all size-$r$ subsets are necessary for odd $h$. For even $h$, at least half the size-$r$ subsets are necessary. Taking just those containing one designated index suffices, since every smaller subset extends to such a subset.

## Limits and checks

The prescribed winner counts and labeled projections do not include named flags or full size profiles. Adding even the sum of squared cell counts for the batch changes the result. Indeed $\sum_z(n_0(z)+d\chi(z))^2$ is strictly quadratic in the shift, so a reported value leaves at most two possibilities regardless of the winner marginals. Under the uniform prior this sum is $N$ times the mean surviving set size. The four-way examples necessarily fail this stronger match. The zero-bit result at $r=h-1$ determines the best choice, and does not identify a terminal name without a separate reader.

[The executable check](threshold.py) enumerates all 38,400 complete depth-three trees on the six-test seed in each setting. It also reconstructs the indexed tables, compares every projection omitting an original position, checks every winner marginal and independently optimizes for every split size through $h=8$. Run `python -BS threshold.py --check` in this directory to reproduce the [two-bit receipt](threshold.json), and `python -BS onebit.py --check` for the [one-bit receipt](onebit.json). [The optional larger construction](FOUR.md) achieves four different scalar counts at every $h\ge6$.

## Grouped winners under a single-test change

There is a different bound if fixed winners are named. Suppose all $h$-batch winner flags agree by name, the joint histograms of their **entire vectors** with every $r$ tests agree, and any two instruments being compared differ on at most one test by name. Partition the names by these vectors. In every class of **at least** $2^r$ names send the parity of the full response word of its least-index member. This costs at most $\lfloor N/2^r\rfloor$ bits in total.

If any two singleton patterns differ on an $h$-batch $J$, the count shift is nonzero so their supports are disjoint. Every winning class for $J$ has disjoint projections in the two settings, with the same margins through $r$. A smallest differing projection on $s$ bits has $s>r$ and an alternating nonzero integer difference, whose positive mass is at least $2^{s-1}$. Each such class must therefore have size at least $2^r$. Every one of its members changes its $J$-pattern, so the single changed test reverses that member's complete parity. The message distinguishes the two settings.

This grouped statement recovers agreement of **all** singleton patterns whenever the message agrees, even the identity of productive last tests. It applies at every $r$ under the single-change and naming conditions. For $r=h-2$, where only opening values and costs are required, it suffices to transmit from classes of size **exactly** $2^r$ by the exceptional-count argument. The four-setting lower examples use a weaker information model.
