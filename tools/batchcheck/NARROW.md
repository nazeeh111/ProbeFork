# How many scalar values can one batch conceal?

Fix $h\ge3$ purchases and $m\ge h$ binary tests. Use uniform distinct full response words. Give the labeled counts through $h-1$ tests, every $h$-batch count table except that of $J$, and the winner counts of $J$ grouped by each $r$-subset of $J$. A winner has a pattern occupied by just one name. The scalar optimum is the largest number of names a depth-$h$ tree can identify. This section asks how many different scalar optima can have *identical* given data.

**Sharp maximum number of different scalar optima**

| Width | $r<\lfloor h/2\rfloor$ | $\lfloor h/2\rfloor\le r\le h-2$ | $r=h-1$ |
| --- | ---: | ---: | ---: |
| $h$ or $h+1$ | 1 | 1 | 1 |
| $h+2$ | 3 | 2 | 1 |
| $m\ge h+3$, $h=3$ | 3 | 2 | 1 |
| $m\ge h+3$, $h\ge4$ | 4 | 2 | 1 |

All nontrivial lower examples change only one test by name. Wider menus can add constant tests. The table concerns actual count tables compatible with the report. It does not specify the optimal alphabet of a simultaneous code when other batches can vary as well.

## Why four answers need four purchases and three spare tests

The [projection argument](THRESHOLD.md) gives at most four distinct singleton patterns on $J$, at most two under the middle column condition and known final yields in the last column. If the singleton pattern is known, every leaf of any complete depth-$h$ tree has known yield, so the scalar optimum is determined. The [one-spare calculation](SPARE.md) determines the scalar without any winner information when $m\le h+1$. The two-spare examples there give two scalar values when any face is missing. The [scalar construction](SCALAR.md) attains three in the first column at width $h+2$ and proves four impossible at this width.

Suppose four distinct count tables on $J$ agree with the given data. Write $F$ for the common number of winners. For $F=0$ all scalar optima agree. Otherwise the four winner supports are disjoint, since the count at every word changes with the integer offset. In particular $4F\le2^h$. Pad each policy to $h$ distinct purchases on each path, preserving every previous success. For a fixed padded tree, all leaves purchasing batches other than $J$ have identical yield across settings. Leaves purchasing $J$ contribute at most $F$ together. Applying the optimal tree for the best setting to the worst shows that the range of scalar optima is at most $F$. With $h=3$ this is at most two, so at most three different integer values are possible regardless of width.

**The probability range is at most $1/8$ under this same four-table condition.** Order offsets so counts on even words increase, and let $k\ge3$ be the distance between the extremes. The low-offset winners are all even, the high-offset winners all odd. Sum the low counts on even words, the high counts on odd words and $k$ for each odd word. This gives the common population $N$, hence
$$
 N\ge k2^{h-1}+2F\ge 8F.
$$
The bound $F/N\le1/8$ follows. The next example attains it while separating all four scalar values. The result assumes that all other $h$-batch tables are fixed. It does not bound the value of learning several unknown tables at once.

## Seven tests, four purchases and 32 names

The first four bits give a primary word $x$ between 0 and 15. Index bits by $0,1,2,3$ from least significant to most. The remaining three give a label $\ell=s+2t+4z$. Use settings $d\in\{0,1,2,3\}$.

* For the first $d$ labels in $(0,1,2)$ include each even-parity primary word. For the other labels in that list include each odd-parity word.
* Add label 3 at words $1,3,4,11,12,14,15$. Add label 4 at word zero.

Each of the first three labels contributes one completion of any proper three-bit primary pattern. Consequently deleting any primary bit leaves the counts fixed, even when retaining all label bits. The legal test $z$ singles out the name with label 4 on every instrument.

| $d$ | Winning primary words | Forced counts in order $0,1,2,3,s,t,z$ | Optimum |
| --- | --- | --- | ---: |
| 0 | 0, 3, 12, 15 | 8, 8, 8, 8, 5, 5, 1 | 8 |
| 1 | 5, 6, 9, 10 | 6, 6, 6, 6, 5, 5, 1 | 6 |
| 2 | 2, 7, 8, 13 | 5, 5, 5, 5, 5, 5, 1 | 5 |
| 3 | 1, 4, 11, 14 | 9, 8, 9, 8, 5, 5, 1 | 9 |

For each of the four winner sets the projections on $\{0,3\}$ and on $\{1,2\}$ both contain every binary pair once. The winner projections on single bits therefore coincide.

### A short hand calculation of all four optima

Let $P$ be the primary subcube consistent with the primary readings before the first label purchase. Call the seven words carrying label 3 ordinary. Call word zero exceptional. Write $K(P)$ for the largest number of edges containing **no ordinary word** that can be obtained by a primary-only tree within $P$ leaving one primary bit unread. On an edge this is the indicator of absence of ordinary words. On higher-dimensional cubes maximize the sum of the two child values over all primary splits.

Every padded path buying at least one label bit has the same count across settings. Check it at $d=0$, when each of labels 0, 1 and 2 occurs at every odd primary word. If a path buys $z$ it can only identify the exceptional name. Indeed, with $z$ alone each edge still contains three names with $z=0$. With $z$ and at least one more label bit, each compatible label among 0, 1, 2 has at least two names. Label 3 could be alone among the permitted labels only after reading all three bits, when at least three ordinary names remain in any primary three-cube. The maximum from opening with $z$ is one.

If a path buys $s$ first among the label tests, then on $s=0$ only the exceptional name can be isolated, and only if there is time to buy $z$. On $s=1$ there is no exceptional name. A success using just $s$ requires an edge free of ordinary words. A success using both $s,t$ requires a square with exactly one ordinary word. Such a square contains a free edge along either subdivision. Simulate the $s=1$ continuation with $t=1$ whenever $t$ is bought, since this is the only productive $t$ answer. Drop label purchases and complete the primary tree down to edges. Each success yields a different free edge. Conversely a tree attaining $K(P)$ identifies one name on each free edge after $s=1$. Interchanging $s,t$ is immaterial.

The best label purchase therefore yields $K(P)+1_{\{0\in P\}}$ when at least two tests remain. With one test left it yields $\max(K(P),1_{\{0\in P\}})$. At a single primary point use its winner indicator. At every earlier position maximize the label yield and the sums of child values for each primary split. The following are the resulting values after two primary purchases, one digit per answer in order $00,01,10,11$.

| Purchased bits | $d=0$ | $d=1$ | $d=2$ | $d=3$ |
| --- | --- | --- | --- | --- |
| 0, 1 | 2112 | 2220 | 2111 | 2221 |
| 0, 2 | 3112 | 3111 | 3002 | 3221 |
| 0, 3 | 2222 | 2111 | 2111 | 2222 |
| 1, 2 | 2222 | 2111 | 2111 | 2222 |
| 1, 3 | 1221 | 2111 | 1220 | 2112 |
| 2, 3 | 2112 | 2220 | 2111 | 2221 |

After any first primary reading $K(P)=2$. At the root $K(P)=4$. Two further maximizations give the forced counts above.

## All larger budgets

Replace each of the four primary bits by the parity of a group of shares. Use group lengths
$$
 1,\quad\lfloor h/2\rfloor-1,\quad\lceil h/2\rceil-1,\quad 1 .
$$
Include all $L=2^{h-4}$ extensions of each word. For each core label in $(0,1,2)$ retain precisely one parity half of the entire primary cube. This gives $32L$ names. Align each core name by its label and all but one designated primary bit, leaving all other names fixed. Just this one test can change. Deleting any one primary bit again preserves all counts.

A primary winner extends to $L$ winners. For a projected subset, every partially observed group contributes uniform bits conditional on the seed winner. A subset of size below $\lfloor h/2\rfloor$ cannot contain both a complete group in $\{0,3\}$ and a complete group in $\{1,2\}$. The completely observed seed bits therefore have the common uniform law established above. This proves the required winner agreement. More generally, for arbitrary positive group sizes the same proof works whenever no reported subset contains the union of groups $i,j$ for any $i\in\{0,3\},j\in\{1,2\}$. In particular it applies when two omitted complementary pairs cross, meaning that their four pairwise intersections are all nonempty. Use the intersections for the four groups.

The lifted optima equal $L(8,6,5,9)$. To attain them, first read all but one bit per group and run the seed tree. For an upper bound sample a seed name and simulate the first $n-1$ requests to a group of size $n$ on a uniform independent tape. On the last request buy the seed parity and determine the final answer. This gives the lifted law because all strict subsets are uniform conditional on that parity. Each label bit also costs a seed query. A lifted success needs every tape entry, since flipping any two unread shares in one group gives another compatible name. Hence at most four paid queries can occur on a successful path. For each fixed tape truncate at four such queries. Every lifted success gives a seed success, since every other compatible seed word would have a compatible extension. Averaging gives the upper bound. The range of the four optimal probabilities is exactly $(9-5)/32=1/8$.

This completes the table. The same probability range can occur at width $h+2$ even though all four values cannot be distinct there. In the [two-spare four-offset formula](SCALAR.md), let the extra-presence indicator be the parity of a set of $\lfloor h/2\rfloor$ primary bits, with labels 1 through $d$ on the even half and the rest of labels 1 through 3 on the odd half. All four winner patterns fix this parity and that of the complementary set, so all lower-order reports agree. Leave unread a bit outside the first set. Exactly $F=2^{h-2}$ resulting edges have no extra, and no tree can have more since only $2F$ primary vertices have no extra. The optima are $2F,F,F,2F$ out of $8F$.

## A single omitted pair can suffice

There is a second construction when the given family of winner projections omits any complementary pair $A,B$ of sizes $a\ge2$, $b\ge3$. It works with no additional omissions beyond those implied by downward closure.

At $h=5$ use primary bits 0 and 1 for $A$, the remaining three for $B$. For $d\in\{0,1,4,5\}$ put the first $d$ labels of $(0,2,3,4,5)$ on even primary words and the rest on odd words. At each primary word having odd $A$ parity add label 1, except at words $5,9,14,17$ where the extra is label 6. There are 96 names. The winning $(A,B)$ parities are $(1,1),(0,0),(0,1),(1,0)$ respectively. The optimal counts at each forced opening, computed by unrestricted recursion, are

| $d$ | Primary openings | Label openings | Optimum |
| --- | --- | --- | ---: |
| 0 | 8, 8, 9, 9, 9 | 4, 4, 4 | 9 |
| 1 | 10, 10, 12, 12, 11 | 4, 4, 4 | 12 |
| 4 | 10, 10, 10, 10, 10 | 4, 4, 4 | 10 |
| 5 | 8, 8, 11, 11, 11 | 4, 4, 4 | 11 |

Lift the seed with share sizes $1,a-1,1,1,b-2$. All reported subsets leave both parities free. The same tape argument, now with five paid queries, multiplies every optimum by $2^{h-5}$. This sufficient condition does not classify every possible family of winner projections.

## Reproduction

Run `python -BS narrow.py --check` from this directory. The [program](narrow.py) constructs name-aligned words, checks all projections, and verifies the four scalar optima by unrestricted recursion through budget eight. It compares the short recurrence against the full recursion at all $4\cdot3^4=324$ primary prefixes of the seven-test seed. The [record](narrow.json) includes all forced counts. These finite computations support the constructions. The range bound, width obstruction and lifts hold for arbitrary budget.
