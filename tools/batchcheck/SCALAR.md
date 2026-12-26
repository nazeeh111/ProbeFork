# A scalar optimum can require two bits with only two spare tests

Consider a binary instrument with $m=h+2$ tests, $h\ge3$ purchases, uniform names and distinct response words. Give the labeled counts through $h-1$ readings and the winner projections of each $h$-batch. A winner on a batch has a response pattern occupied by just one name. Fix one batch $J$ whose downward-closed family of winner projections omits both parts of a partition $J=A\sqcup B$. The total number of winners is always supplied, so both parts are nonempty. Relabel to ensure $a=|A|\ge2$ and write $b=|B|\ge1$.

**Three different optimal counts remain possible even if every other batch of size $h$ is given in full.** Only one test need change by name. A local clarification therefore requires at least two bits in the worst case, even when the only requested output is the maximum number of names that can be identified. The message length must be fixed by the initial reports or the code must be prefix-free.

## Five tests and three purchases

Write the three primary bits as $u,v,q$, in increasing order of significance. The two remaining tests give the low and high bits of a label $\ell$. A word has integer value $u+2v+4q+8\ell$. Include the following words in setting $d\in\{0,1,2\}$.

| Label | Primary patterns, as integers |
| --- | --- |
| 0 | 0, 1, 2 |
| 1 | 1, 2, 3, 4, 7 |
| 2 and 3 | The first $d$ labels use even primary parity (0, 3, 5, 6). The rest use odd parity (1, 2, 4, 7). |

Each support has 16 words. Its mask is the sum of $2^w$ over its words $w$. A forced count is the optimum among strategies required to start with the indicated test.

| $d$ | Support mask | Winning primary patterns | $(u\oplus v,q)$ on winners | Forced counts | Optimum |
| --- | --- | --- | --- | --- | --- |
| 0 | `0x96969e07` | 0, 3 | (0, 0) | 4, 4, 4, 2, 2 | 4 |
| 1 | `0x96699e07` | 5, 6 | (1, 1) | 3, 3, 2, 2, 2 | 3 |
| 2 | `0x69699e07` | 4, 7 | (0, 1) | 2, 2, 2, 2, 2 | 2 |

Here is a short way to check the table by hand. After two tests $i,j$ each entry below gives the best yield from a third test at the four answers $00,01,10,11$ in that order. Count the singleton outcomes of each remaining test and take their maximum. Write $s,t$ for the two label bits. Interchanging $u,v$ has no effect.

| First two | $d=0$ | $d=1$ | $d=2$ |
| --- | --- | --- | --- |
| $u,v$ | 1001 | 0111 | 1001 |
| $u,q$ or $v,q$ | 1111 | 0101 | 0101 |
| $u,s$ or $v,s$ | 1010 | 1010 | 1010 |
| $u,t$ or $v,t$ | 1010 | 1010 | 1010 |
| $q,s$ or $q,t$ | 0020 | 0020 | 0020 |
| $s,t$ | 1000 | 1000 | 1000 |

For each possible first answer, maximize the appropriate row sum over second tests, transposing the four numbers as a two-by-two matrix if the ordering is reversed. Add the two maxima. For instance, starting with $u$ in setting 1, a negative reading has best yield one and a positive reading has best yield two.

## The lift to every omitted complementary pair

Use one bit of $A$ for $u$ and replace $v$ by the parity of the other $a-1$ bits. Replace $q$ by the parity of $B$. Include all $L=2^{h-3}$ extensions of each seed word, giving $16L=2^{h+1}$ names. The assignments for labels 0 and 1 stay fixed. For each of labels 2 and 3, every primary word of the required parity occurs once. Align these names by the label and all primary bits except one designated bit of $B$. Only that bit can change.

Deleting any primary bit leaves identical count tables. Indeed each of labels 2 and 3 contributes one completion per assignment of the other primary bits. Thus every other $h$-batch agrees in full, as do all shorter counts. The winning $J$-patterns are exactly the extensions of the winning primary patterns in the table. Each setting fixes both group parities on its winners. Every reported winner subset omits at least one bit from each group, so its winner counts are uniform and independent of the setting.

For attainment first read all but one share of each of $v,q$, then run the seed strategy. Conversely, sample a uniform seed name and simulate any lifted strategy with separate uniform tapes of lengths $a-2$ and $b-1$ for the two groups. Return tape entries in request order until asked for a group's final share, when a seed query buys the parity and determines the answer. Each of $u,s,t$ also costs a seed query. This generates the exact conditional law of all revealed shares even with adaptive ordering, since a proper subset of each group is uniform conditional on its parity.

Every successful path has used all tape entries, since flipping two unread shares in a group would otherwise give a different compatible name. It can therefore have used at most three paid queries. Its seed name must be isolated by those paid answers because any compatible seed word has a compatible extension. For each fixed tape truncate at three paid queries. Every lifted success is a seed success, so averaging bounds the lifted counts by $L$ times the seed optima. The three optima are exactly $4L,3L,2L$. As probabilities they are $1/4,3/16,1/8$ at every budget.

Run `python -BS scalar.py --check` from this directory. The [checker](scalar.py) tries all $5\cdot4^2\cdot3^4=6480$ complete decision trees per seed setting. Padding a singleton preserves it. A separate recursion checks the [record](scalar.json) for every ordered split $a\ge2,b\ge1$ through budget eight. The proof above applies to arbitrary budget.

## Why a fourth scalar value is impossible under this conditioning

Here keep $m=h+2$ and fix all other $h$-batch counts in full. Suppose four settings have the same reports and four different count tables on $J$. We may assume a positive common winner total $F$, since otherwise all last-action yields are known. On the primary cube the face sums agree, so the counts differ by integer multiples of full parity. Each primary count lies between zero and four. Four choices must span at least three offsets. A span of four makes one extreme entirely zero or four, impossible for $F>0$. Hence the offsets are $0,1,2,3$, ordered so the count increases on even words.

At every even primary word the low setting has zero or one of the four labels and the high setting has three more. At odd words the roles reverse. Thus exactly three labels are added or removed at each word. The fourth label is unchanged. On any adjacent pair of primary words these unchanged labels must agree in each of their two bits. Indeed, retaining the $h-1$ common coordinates and either label bit gives a fixed $h$-batch, so the three changed labels must have matching counts of that bit at the two endpoints. The cube is connected. Reverse label bit polarities if necessary to make the common unchanged label 0.

Write $r(x)\in\{0,1\}$ for the presence of label 0 at primary word $x$ in the two extreme settings. The low setting thus has labels 1, 2 and 3 at every odd primary word, plus label 0 wherever $r=1$. Its full counts determine all histories using at least one auxiliary among exactly $h$ purchases, even in the middle settings. All four settings' primary winners follow from the offsets. They occur on even words with $r=1$, even words with $r=0$, odd words with $r=0$ and odd words with $r=1$, respectively.

Pad any policy to $h$ distinct purchases. If one auxiliary is used, the remaining primary uncertainty is an edge. There is a singleton only on auxiliary answer zero and only when $r$ vanishes on the edge. If both are used, the remaining primary uncertainty is a square. Each of labels 1, 2 and 3 occurs twice, so the only possible success is on label 0, when exactly one vertex has $r=1$. These facts can be checked on the low setting. All successful paths therefore follow zeros whenever they ask an auxiliary. Their primary subcubes are disjoint, since any two different successful leaves must diverge at a primary answer.

For either middle offset, every such productive edge or square contains a primary winner. Thus the two middle scalar optima are both $F$, attained by buying all primary tests. For either extreme let $E$ be the largest number of edges with $r$ identically zero among the leaves of a full primary-only tree of depth $h-1$. Follow an arbitrary padded policy with all auxiliary answers fixed to zero. Remove auxiliary nodes, truncate purely primary paths to length $h-1$, and extend any shorter paths with unused primary queries. Each productive edge survives as an empty edge, and each productive square yields an empty edge regardless of its chosen subdivision. So the number of successes using auxiliaries is at most $E$, and primary-only successes number at most $F$. Conversely choose a primary tree attaining $E$. Buy an auxiliary on its empty edges and complete the primary batch everywhere else. Since an extreme winner has $r=1$ none is lost. The two extreme optima are both $F+E$.

Consequently three is the largest number of distinct scalar optima compatible with the reports if only one $h$-batch may vary at width $h+2$. This does not give a three-symbol code when other $h$-batch tables are themselves uncertain.

Run `python -BS offsets.py --check` from this directory to check the [four-offset identity](offsets.py) directly. The [record](offsets.json) covers all 36 and 4,900 functions $r$ balanced separately on each parity at budgets three and four. It uses canonical settings with labels 1 through $d$ on even words and the remaining labels on odd words, with label 0 wherever $r=1$. These yield the same final-action counts as any admissible settings with the given $r$. An unrestricted recursion on response supports computes the four optima. A second recursion restricted to primary tests computes $E$.
