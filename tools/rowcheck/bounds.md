# Why the constructions work

A menu is a binary table with one row per equally likely diagnosis. The upgraded tables A and B have distinct complete rows and share every column except $e$. For a fixed subset $J$, the **named successes** are the row indices whose projection onto $J$ occurs exactly once. A profile is the multiset of positive cell counts. Labeled counts also specify which response word each count belongs to. The three kinds of agreement are checked separately.

## A characterization of equal named successes

Delete $e$ and call the remaining coordinates ordinary. An occupied ordinary word is either a singleton or a doubleton. In a doubleton both arms have to separate the two rows. Consequently $e_A \oplus e_B$ is constant on the ordinary word. Color the word changed or unchanged according to this bit.

**Claim.** The named successes agree for every subset if and only if each ordinary cell meeting both colors contains a doubleton of each color. A cell here fixes any subset of the ordinary coordinates and their values.

In a one-color cell, adding $e$ preserves the two sides or exchanges them. In a two-color cell satisfying the condition, each side contains at least two rows. This proves sufficiency. Conversely, choose a closest pair of oppositely colored occupied words in a two-color cell. Their interval consists of all words agreeing with them wherever they coincide. Any third occupied word there would give a closer opposite pair. If both endpoints are singletons, adding $e$ separates them in exactly one arm. If only one endpoint is a singleton, the identity of the isolated doubleton member changes. Thus both endpoints must be doubletons.

[The direct census](geometry.py) checks this equivalence with three ordinary bits. At each of eight positions there are seven possibilities after sorting rows with equal ordinary words by $e_A$. The possibilities are empty, four ordered singleton responses, and two orders for a doubleton. This gives $7^8-1=5{,}764{,}800$ nonempty configurations before symmetry. Permuting and complementing ordinary bits or complementing the B upgrade preserves both sides of the characterization. The [verification](evidence/geometry.json) covers 5,278 representatives of occupancies with colors and performs 84,200 orientation checks. Orbit weights sum to the full count.

## Necessary width and horizon

Opposite-color singletons are at least three bits apart. Distance one immediately violates the criterion. At distance two the remaining two vertices in their square would have to be doubletons with opposite colors. Each is adjacent to both singletons, which violates the criterion again.

If all singleton words have one color, the two full supports agree up to complementing $e$. A bijection between rows then preserves the best total count and the scores after forcing each first test. This also covers an empty singleton population. Otherwise take an unchanged singleton $y$ and a nearest changed singleton $x$. Fix their common ordinary coordinates. No other changed singleton can be in that cell, since it would lie strictly closer to $y$. Each doubleton contributes one row on each side of $e$. Adding $e$ therefore exposes a labeled discrepancy. In a menu of width $m$ the subset uses

$$
m-1-\operatorname{dist}(x,y)+1\ \le\ m-3
$$

tests. Agreement through order $k$ forces $m\ge k+4$. A tree with at most $k$ purchases has the same count on both sides because its leaf sizes follow from those labeled laws. These arguments concern the optimal **count** under the uniform prior.

The [22-row construction](README.md#inspect-the-first-example) attains both thresholds at $k=2$. The lift below raises $k$, width and budget by the same amount.

## Parity lifting preserves both individual prices

Take the product of a seed table with all $2^d$ auxiliary words $z$. Keep the ordinary tests, expose the $d$ bits of $z$ and replace $e$ by $e\oplus\operatorname{parity}(z)$. Call the $d+1$ auxiliary and masked tests shares. A proper subset of shares is uniform independent of the seed row. All shares together encode $(z,e)$ bijectively. Thus labeled agreement through order $k$ lifts to agreement through $k+d$. For projections containing all shares each seed profile is repeated $2^d$ times. On other projections the labeled counts already agree.

A fixed subset with fewer than $d$ shares cannot isolate any row. Exactly $d$ shares leave one extension per seed row compatible with the ordinary answers. All shares add the seed reading $e$. This proves equality of named successes after lifting and adds $d$ to every finite minimum certification depth.

For distinct seed rows, let $V$ be the optimal number certified at budget $b$. Each constrained price is $V$ minus the best feasible count with the specified row solved or missed. An infeasible constraint costs $+\infty$. The reader always certifies a singleton.

1. **Simulate.** Fix a deterministic lifted tree at budget $b+d$. A seed tree uses a tape of $d$ bits to answer the first $d$ distinct share requests in their requested order. If the last share is requested, pay for $e$ and determine the answer by parity. Each ordinary test costs one seed query. Stop before the next paid request would exceed $b$. Known requests can be skipped.
2. **Count.** Every lifted success uses at least $d$ shares and survives truncation. It maps to a seed success on a particular tape. This is injective since the seed row and ordered share replies regenerate the path, and $d$ share replies determine $z$ given that row. Thus the lifted optimum is at most $2^d V$, attained by reading $z$ first. Any deficit equals the sum of the seed deficits across tapes plus the number of seed successes having no lifted preimage.
3. **Require a success.** Its image on one tape must certify the seed row, incurring at least its seed solve price. If this is impossible in the seed, it is also impossible after lifting.
4. **Require a miss.** Assume all $N\ge2$ seed rows are distinct. The price of missing any one of them is at most two. In an optimum solving the chosen row, omit the split that isolates it and run the sibling subtree with nonsplitting steps removed. The chosen row joins one nonempty sibling leaf, spoiling at most one other success. Now consider a failed lifted copy. If some simulated tape misses the seed row its deficit already pays this price. Otherwise every tape solves that row. The failed path must have used $r<d$ shares, since at $d$ or more there is no truncation and each compatible seed row has exactly one extension. All $2^{d-r}\ge2$ tapes extending that reply prefix lack a lifted success on this seed row. Any preimage would follow the same failed path. Their extra successes cover the miss price.
5. **Attain either bound.** Read $z$ first. Use a constrained seed tree on the one designated branch and unconstrained optima elsewhere.

In particular every copy has the same two absolute prices. In A, the four mandatory rows remain mandatory and each of the five costly rows still costs exactly one success to include. In B, all nine reachable rows remain optional. Using independent choices of the 16 seed optima on the $2^d$ branches yields at least $16^{2^d}$ distinct optimal sets in B.

This lower bound is strict for $d\ge1$. With one auxiliary bit, the B lift has 3,556 attainable sets and **468 distinct optimal sets** of size six. Buying the auxiliary bit first accounts for only $16^2=256$. One [explicit tree](test_rowcheck.py) certifies rows $\{0,2,3,5,20,25\}$, five in the $z=0$ half and one in the $z=1$ half. This is why the proof indexes simulations by the ordered share replies. For larger $d$, buy $d-1$ auxiliary bits first. Each branch leaves this same one-bit problem up to a known parity offset. Independent choices on these branches give at least $468^{2^{d-1}}$ optimal sets.

[The implementation](lift.py) adds $N+1$ or $-(N+1)$ to the reward for solving a particular row. This enforces the desired constraint whenever feasible. On 165 small supports the result is compared with full solved-set enumeration after lifting. The [record](evidence/lift.json) includes 4,536 row checks, 2,304 of which have miss price two, and the main example through order four. Distinct rows matter. With clean classes of sizes two and one and a single separating test, forcing a miss costs three.

## Finite population searches at six tests

Both searches assume five ordinary binary tests, one upgrade, distinct upgraded rows, labeled agreement through order two, identical profiles and identical named singleton sets on **all 64 subsets**, and a three-purchase budget. The width and horizon proof above applies at arbitrary orders. The following population counts are specific to this finite problem.

### Reduce the signed assignments

Both singleton colors are necessary for either a value difference or disjoint optimal openings. Complement ordinary bits to move an unchanged singleton to $00000$. Complement both upgrades if needed so that this singleton has $e_A=1$. On each old word let $f$ be the sign $2e_A-1$ at a changed singleton and zero elsewhere. Let $g$ be the analogous function on unchanged singletons.

1. If $f(x)\ne0$, the Hamming weight of $x$ is at least three. Choose the ten weight-three values in $\{-1,0,1\}$. For each ordinary bit $j$, labeled agreement on $\{j,e\}$ forces the sum of $f$ on $x_j=0$ to vanish. This uniquely determines the weight-four value with bit $j$ zero. The marginal of $e$ then determines the weight-five value. Discard values outside the ternary alphabet. Permutations of the five coordinates and exchange of A and B leave 37 representatives.
2. Enumerate $g$ with $g(0)=1$ on words at distance at least three from the support of $f$. For a projected ordinary cell $C$, write $f(C),g(C)$ for the signed sums and $s$ for its mass. The two counts after adding $e$ are $(s\pm(f(C)+g(C)))/2$ in A and $(s\pm(g(C)-f(C)))/2$ in B. Their sums of squares differ by $2f(C)g(C)$. Equal profiles imply $\sum_C f(C)g(C)=0$ on each projection. For three or more ordinary tests the colors of singletons are already separated. The remaining projections leave 21 signed pairs, nine with six singletons, nine with eight and three with ten.
3. Place doubletons on unused words. Their locations determine the full supports and all scores. Their alignment determines the row names. Each adds one to both sides of $e$ in its projected cell. Compare sorted counts for each projection containing both signed colors. Cells whose two counts already agree up to exchange can be canceled from both histograms. This last check enforces profiles exactly.

The counts describe normalized search records. Different choices of anchor or remaining coordinate symmetries can represent equivalent tables. No frequency estimate follows.

[A second check](test_reduction.py) partitions the 16 possible changed sites into two halves. It matches opposite six-vectors of totals and first moments across the halves, covering all $3^{16}$ ternary assignments without solving for particular signs. The 37 permutation and sign orbits partition the 5,132 surviving nonzero assignments exactly. It also checks the 21 pairs by parity characters. Write $\widehat f(I)=\sum_x(-1)^{\sum_{i\in I}x_i}f(x)$ and similarly for $g$. On the projection to $J$ the sum $\sum_C f(C)g(C)$ equals $2^{-|J|}\sum_{I\subseteq J}\widehat f(I)\widehat g(I)$ by character orthogonality. Induction on $|J|$ makes vanishing of all projected sums equivalent to vanishing of every character product.

### Two checks of doubleton placement

[minimum.py](minimum.py) enumerates locations through population 22. Every interval between opposite singletons must contain at least two doubletons. For a proposed doubleton $z$, if its interval with a singleton contains no other doubleton, $z$ must have that singleton's color. Reject conflicting requirements. This is sufficient. In a mixed cell choose a closest opposite pair. The two-singleton test rules out two singleton endpoints. A singleton and a doubleton would force the doubleton's color. Hence both endpoints are doubletons.

[decision.py](decision.py) instead branches on mandatory neighbors. At distance three all six interior vertices in the interval between opposite singletons are adjacent to one endpoint. A doubleton adjacent to a singleton must have its color. Thus at least one neighbor of each endpoint in that interval is required. The recursion branches on the first chosen member of each unmet requirement, excluding earlier members. It fills unrestricted positions when all requirements are met. Finally consider every pair of occupied words whose interval contains no third occupied word. An edge with a singleton endpoint requires equal colors. A conflict is exactly an opposite singleton pair on an edge or a doubleton forced both ways. The closest-pair argument again proves sufficiency.

In each search the first two purchases are explicitly optimized with independent choices on the two branches. A final split on at most two distinct words certifies all of them. With more words it certifies one exactly when some coordinate isolates a row. A redundant choice is equivalent to a wasted purchase and cannot increase the maximum. The [first search](evidence/minimum.json) checks the full 64 subsets on every retained separation. The [second search](evidence/decision.json) retains the six scores when each initial test is prescribed. The replay compares the numbers of matching pairs and value gaps at every shared population.

### Finite results

**Twenty-two rows are necessary and sufficient for a value gap under these six-test assumptions.** The 21 singleton assignments all have even size and each doubleton adds two. The first search covers 10,562,196 placements on fewer than 22 rows. Exactly 20,446 survive the checks and none has a gap. Among 17,399,250 placements at 22 rows, 49,612 survive and 72 have a gap. Each count is for a signed singleton assignment and a set of doubleton positions admitting some alignment. Multiplicity from alternative alignments is ignored.

**Eighteen rows are needed for different scores under a prescribed opening, and 26 for disjoint optimal openings.** The table gives the [second enumeration](evidence/decision.json) through 25 rows. Unlisted populations have no surviving records with both singleton colors. For each arm $i$ let $Q_i(j)$ be the best count if the first test must be $j$. The final three columns count records with $Q_A\ne Q_B$, records with unequal maxima, and records for which $\max_j (Q_A(j)+Q_B(j))<\max Q_A+\max Q_B$, respectively.

| Rows | Matching records | Different prescribed scores | Value gap | Disjoint openings |
|---|---:|---:|---:|---:|
| 14 | 130 | 0 | 0 | 0 |
| 16 | 668 | 0 | 0 | 0 |
| 18 | 4,194 | 70 | 0 | 0 |
| 20 | 15,454 | 868 | 0 | 0 |
| 22 | 49,612 | 3,520 | 72 | 0 |
| 24 | 132,742 | 9,964 | 468 | 0 |

All 202,800 records have a common optimal opening. If one singleton color is absent the two prescribed-score vectors agree by the support argument above. The [18- and 26-row examples](README.md#when-the-first-measurement-must-change) witness the first possible changes of the respective kinds. The 18-row example also changes which first tests are optimal.
