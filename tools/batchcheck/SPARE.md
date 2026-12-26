# The exact message requirement with few spare tests

Use the reports and local code of [the threshold theorem](THRESHOLD.md). There are $m$ binary tests, at most $h\ge3$ purchases, $N$ equiprobable names and distinct full response words. The controller sees the public counts, the clarification bits and the answers to purchased tests. It receives no extra hints from the instrument or terminal reader about which tests to use. A separately informed reader supplies any final verdict.

For a fixed $h$-batch $J$, let $\mathcal D_J$ be the downward closure of its reported winner subsets, including the empty set. The initial report also gives all labeled counts through $h-1$ tests. The objective is to maximize certified count, then minimize total purchases over names. A price below always refers to this minimum cost among count maximizers, with any first-test restriction imposed in advance.

The following are worst-case bounds on the maximum length of a clarification on any single batch. A bit sent on one batch depends only on its local counts and the common report. Use fixed-length or prefix-free messages. The task includes computing the optimal count and cost, pricing first choices and selecting optimal measurements. The bounds do not count the description length of the initial report.

* At $m=h$ no extra bits are needed.
* At $m=h+1$ no extra bits are needed for **values and prices alone**. For an executable policy zero suffice exactly when each $(h-1)$-set $S$ belongs to at least one of the two families $\mathcal D_{S\cup\{j\}}$ with $j\notin S$. Otherwise the worst-case bound is one.
* At every $m\ge h+2$ the criterion of [the threshold theorem](THRESHOLD.md) is sharp even for the pair of numbers **optimal count and minimum cost**. For $J$ the bound is zero when every face $J\setminus\{j\}$ is reported, one when some face is missing but the reported family meets every complementary pair of subsets of $J$, and two otherwise. Take the maximum over $J$. The example here uses costs to distinguish two of the three settings. A [separate construction](SCALAR.md) forces two bits for the optimal count alone at the same width.

All lower bounds concern indistinguishable reports in a finite class of possible instruments. They say nothing about how often the bound is needed under sampling. Each narrow lower example can change just one test by name. The two-spare constructions allow the names identified by a fixed batch to change.

## No spare test

At $m=h$ use the given counts for every shorter history. Every singleton is already solved, and all names can be distinguished using all tests. With one test left two remaining names must split. This determines the best continuation and its cost by backward induction.

## One spare test

After $h-1$ purchases only two test indices remain. The possible numbers of names are $n=0,1,2,3,4$, with respective optimal counts $0,1,2,1,0$. This follows from the corresponding subsets of a binary square. Purchase costs in that order are $0,0,2,3,0$. In particular a full square has no singleton on a single split. Earlier continuation values, costs and opening prices now follow solely from the labeled counts.

To choose the last action only a cell of size two can need clarification. If the winner count is supplied for the cell on one extension, take that extension if it separates both names, otherwise take the other. At least one must split. Without coverage of every cell, one bit per ambiguous batch suffices. In the [shift argument](THRESHOLD.md#upper-bounds) retain only count tables having entries at most two, since each $h$-word has one remaining binary coordinate. If two feasible shifts differ by two, each entry of either extreme equals zero or two, so both extreme singleton patterns vanish. Three shifts with the same positive winner count are impossible. Our bound uses this width restriction. A decoder testing general unbounded integer completions can send extra bits.

For necessity suppose neither extension of some $S$ supplies the $S$ winner marginal. Let $x$ be the $h-1$ responses in $S$ and let $y,z$ be the other two tests. At every $x$ include one name with $(y,z)=(0,0)$ and a second with the following responses.

| Parity of $x$ | Instrument A | Instrument B |
|---|---|---|
| Even | 01 | 10 |
| Odd | 10 | 01 |

Align the names by complementing one chosen bit of $x$ in B and retaining $y,z$ for each name. This maps the first support to the second. It changes one column globally and preserves both the fixed diagnoses by name and every fixed size profile. It allows a signed relabeling of the readings.

Every projection omitting a bit of $x$ is the same in both instruments. The remaining projection onto $S$ has count two at every word. On either batch extending $S$, exactly the cells of one parity of $x$ have both names isolated. Omitting any bit of $x$ balances the two parities in the winner histogram even if the extension bit is given. The specified reports therefore agree.

Read $x$ first and then the test separating the last two names. Each instrument permits all $2^h$ names to be solved. For a fixed $x$ follow the common policy on the all-zero pair $(y,z)$. If it buys both $y,z$, some bit of $x$ remains unread so neither all-zero copy is isolated. If it buys at most one, in at least one instrument the other name at that $x$ gives the same transcript. Both names in that instrument then fail. In either case at most two of the four names across the two instruments can be solved. A fixed last choice after reading $x$ attains the pooled upper bound of $2^h$ out of $2^{h+1}$. This proves the gap even with an informed reader and after allowing randomized policies by averaging.


## Two spare tests

Start at budget two with four coordinates $x,y,s,t$ in increasing bit order, $x$ least significant. Each row below lists all eight response words by integer, in common name order within each example. The decimal mask is the sum of $2^w$ over these words $w$. The last column is the vector of certified counts when the first test is prescribed. These entries can be checked by trying each of the three remaining tests after each first reading.

| Mask | Words | Winning $xy$ pattern | Forced counts |
|---|---|---|---|
| 4974 | 1,2,3,5,6,8,9,12 | 11 | 1,1,1,1 |
| 5022 | 1,2,3,4,7,8,9,12 | 01 | 2,1,1,1 |
| 58980 | 2,5,6,9,10,13,14,15 | 11 | 1,2,1,1 |
| 59028 | 2,4,7,9,10,13,14,15 | 00 | 2,1,1,1 |
| 59796 | 2,4,7,8,11,13,14,15 | 10 | 1,1,1,1 |

Use the first two rows as one example and the last three as another. Each elementary change replaces two opposite corners of the $xy$ square at fixed $s,t$ by the other two corners. Align the names by flipping $x$ on both changed words. Thus every projection omitting either $x$ or $y$ agrees within the example, even when both auxiliary tests are retained.

### Lifting both bits

Partition the designated $h$-batch as $J=A\sqcup B$ with nonempty parts of sizes $a,b$. Replace $x$ by $a$ shares and $y$ by $b$ shares. Each seed word contributes all the assignments with the specified parities in the two groups. Put $L=2^{h-2}$. Each instrument now has $8L$ names. Align the free shares in the same order and change only the first share of $x$ when required. Any projection missing a primary bit has the same counts across the settings. Indeed, conditioned on the original row, a proper subset of a group's shares is uniform. Its parity is hidden, and the seed projections omitting that bit agree. Consequently all $(h-1)$-set counts and the full tables of every other $h$-batch agree.

Any seed tree can be run by first reading all but one share in each group. Conversely, use two independent uniform tapes of lengths $a-1,b-1$, indexed by the order in which shares are requested. Each time the final share of a group is requested, make a paid query to its original bit and use parity to return the answer. Both auxiliaries cost a paid query each. This sequential experiment has the lifted distribution. At each step unrevealed free shares remain fair conditional on the original row and all revealed answers.

An isolated lifted name requires at least $a-1,b-1$ shares respectively. Otherwise flipping two unread shares in the same group gives a second compatible name. Thus it has made at most two paid queries. Its seed row is also isolated by those paid answers, since any other compatible seed row would have a compatible lifted extension. For fixed tapes truncate the simulated tree at two paid queries. Every lifted success gives a seed success. Averaging shows that the optimal lifted count is exactly $L$ times the seed optimum. Furthermore, for a count-optimal lifted tree, **every** tape induces an optimal seed policy, and all its seed successes transfer back to the lifted tree on that tape. This follows from equality in the two finite upper bounds.

### One missing face

For masks 4974 and 5022 take $a=h-1,b=1$. The winners on $J$ have $y=1$ and respectively odd or even $x$-share parity. Every proper subset of $J$ gives identical winner counts except $A$. The optimal counts are $L$ and $2L$. Label the $h-1$ positions of any missing face as $A$. This establishes one-bit necessity even for the scalar count. These two primary-batch profiles agree. The claim does not extend to every unaffordable batch.

### An omitted complementary pair

For masks 58980, 59028 and 59796 let $A,B$ be any omitted complementary pair, choosing $a\le b$. Every reported subset misses a bit of each part. The winning patterns in the table therefore induce identical winner histograms on all reported subsets. The lifted optimal counts are $2L,2L,L$.

No controller using the same inputs can be count-optimal on the first two settings. Its first **paid** choice for a common pair of tapes would have to be both $y$ and $x$, by the forced counts. More precisely, the maximum number solved with one common policy for these two settings is $3L$ in total. The paid opening gives the upper bound on each tape by summing the two forced values. For attainment on the seed buy $x$, then $y$ after zero and $s$ after one. Lift this tree by prepaying the free shares. Each setting has its own terminal reader.

Even the count and minimum cost together give three distinct numerical outcomes. The minimum purchase totals for the first two settings are
$$
 C_1=8hL-2(a-1)L,\qquad C_2=8hL-3(b-1)L.
$$
Indeed they differ since $b\ge a$, $b\ge2$. The third setting has smaller count. Hence at least three local messages are required, or two bits in the worst case. This proves the two-bit necessity for the joint objective even without requiring an executable controller.

To see the cost formulas, first fix a tape. Every seed optimum must buy the unique best first test and continue with a second paid query on both outcomes, since each of the two resulting groups has size at least three and must contribute one success. The possible second tests follow from the table.

* **58980.** First buy $y$. At $y=1$ the five words are $2,6,10,14,15$. Only $x$ gives a singleton. These five paths must buy all $h$ tests in the primary batch. At $y=0$ the three words are $5,9,13$. Only an auxiliary can succeed. Its one winner needs all free shares, so it also costs $h$. The two misses can each save at most $a-1$ purchases.
* **59028.** First buy $x$. At $x=0$ the four words are $2,4,10,14$. Only $y$ gives a singleton. At $x=1$ the four words are $7,9,13,15$. Only an auxiliary can succeed. The same reasoning permits savings of at most $b-1$ on each of three misses.

Average over tapes and convert back to total cost over $8L$ names. For attainment, finish the first parity before buying anything in the other group. When the second paid query needs the other parity, read its entire group. When it needs an auxiliary, buy that test first and request the other group's free shares only after its singleton outcome.

This also proves that the minimum-cost optimal openings are exactly $B$ for the first setting and $A$ for the second. Buying any share of the required first parity first is compatible with attainment. Buying an auxiliary or completing the wrong parity first loses count by the paid-query bound. Buying a free share in the other group first forces that purchase on every one of the auxiliary misses. The largest possible saving then falls by $2L$ or $3L$ respectively, and this reduced saving is attained by prepaying just that share before the preceding construction. In particular, with at least two shares in each group the count-optimal opening sets overlap. The minimum-cost opening sets remain disjoint.

Additional constant tests can pad the width without affecting the argument. The lower bounds use the reporting model, which allows such tests. All examples at the indicated minimal widths use nonconstant tests.


## Reproduction

Run the [driver](spare.py) from this directory with Python 3.11+ and a C++17 compiler.

~~~sh
python -BS spare.py --scratch ../../work/native --check
~~~

The [ternary solver](ternary.cpp) uses one array entry per vector of unread, zero or one states. Full assignments have their observed multiplicities. Every shorter assignment sums two extensions. At each history the solver allows a stop with its current singleton count or a purchase with the two child values and the current mass added to cost. For a pooled problem, decisions depend on raw histories only and the reader knows the true instrument. This calculation does not import the simulator, Python planner or table decoder.

The [receipt](spare.json) covers budgets two through ten, including all 45 ordered split sizes. Its keys give family, budget, length of group $A$ or zero for the one-spare example, then setting index. Family 0 uses one spare test. Families 1 and 2 are the two- and three-setting examples at width $h+2$. In families 0 and 2, the extra final index records the pooled calculation on the first two settings. The checks cover projection equality, every subset of the designated winner reports, paid-opening counts, minimum costs and the exact price of buying one wrong free share before following the best policy.

The executable checks are finite corroboration. The tape and capacity arguments above apply at arbitrary budget.
