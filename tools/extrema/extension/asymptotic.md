# Asymptotic bounds on the minimum row count

Use the assumptions in [the basic bounds](scaling.md). There are $k+3$ binary tests, only one changed, and a strict refinement to singleton classes in both arms. The hypotheses have uniform mass. Write $n_k$ for the least row count allowing different optimal certification values at depth $k+1$, and $b_k$ for the least allowing adaptivity to help in only one arm. Matching means identical labeled laws through order $k$ and identical indexed cell-size multisets for every subset.

Write $r(z)$ for the largest integer $r$ with $r(r+1)/2\le z$, and put $T(z)=\max\{0,z-\max(10,r(z))\}$.

**Claim.** For $k\ge5$, putting $q=k+1$,
$$
2^k+2\max\left\{\left\lceil\frac{k+4}{2}\right\rceil,\ T(q-2)+1\right\}
\ \le\ n_k\ \le\ 2^k+2(q-r(q))+6,
\qquad n_k\le b_k\le 2^k+2q+2 .
$$
For $k\ge54$ the lower and upper bounds on $n_k$ are at most **eight rows apart**. Indeed $q\ge55$ gives $r(q)\ge10$ and $q-r(q)=T(q)$. The width of the interval is therefore at most $2(T(q)-T(q-2))+4\le8$. At $k=53$ the offsets from $2^k$ are 86 and 96. See the [integer checks](audit/arithmetic.txt) for these and the small-order intervals.

Since $r(z)=\sqrt{2z}+O(1)$, both endpoints for $n_k$ yield the same expansion up to a bounded remainder. For $b_k$ the lower bound is inherited from $n_k$ and the upper bound has a bounded remainder after $2^k+2k$. Together these give
$$
n_k=2^k+2k-2\sqrt{2k}+O(1),\qquad
b_k=2^k+2k+O(\sqrt{k}).
$$
Both $(n_k-2^k)/k$ and $(b_k-2^k)/k$ tend to two. The [constructions](construction.md) prove the upper bounds. This note proves the improved lower bound. The shorter argument in [the basic bounds](scaling.md) already gives $2^k+\Theta(k)$.

## Reduction to a parity class and two extra tests

The small-volume argument in [the basic bounds](scaling.md) shows that either each arm has at least $2^k+2^{k-1}$ distinct response words absent from the other, or the residual rows have the following form. In the former case the four required common rows give an excess over $2^k$ of at least $2^{k-1}+4\ge2k+4$ for $k\ge5$, which covers the stated lower bound. We analyze the latter case.

The changing rows form the parity class $\theta$ of $d=k+1$ binary coordinates. Each coordinate has a group of tests, all giving that coordinate on these rows, after fixed bit complements. A choice of one representative per group leaves two spare tests, each a constant or an additional group member. There are $g\le2$ groups with more than one member. There are $n=d-g$ groups with just one test. The common rows are distinct and all violate the group equalities or constant labels. Indeed, the two parity classes together already use every consistent word. Call a test **regular** at a given prefix if it reads an as-yet-unmeasured group. As soon as one member is read, its remaining copies become constants on the residual rows.

We prove a stronger conditional result for this abstract model. The budget is $d$. The common set $H$ may be arbitrary and need not itself satisfy any profile equations. A loss is a row in a terminal cell of size at least two. On any regular first test the two children have the same form with dimension $d-1$ and respective budgets $d-1$. Arbitrary policies can be completed to the budget without repetitions.

A **frame** $F$ selects one test from each group. A frame word $x$ is called a site. Write $h_x$ for the number of common rows projecting onto it. The remaining two tests have prescribed values at every site on the consistent words. The common rows there are indexed by the two-bit discrepancies with these prescriptions. The possible discrepancies are $10,01,11$, each at most once. Call a site **mixed** if both $10$ and $01$ occur. Set
$$
 W_i(F)=\#\{x:h_x>0,\ \mathrm{parity}(x)=i\}
 +\sum_{\mathrm{parity}(x)\ne i}(h_x-1)_+ ,\quad i=0,1.
$$
Both weights are nonnegative, each site contributes at most two to either weight, and their sum is $|H|$. Conditioning on a regular probe restricts the weights to the corresponding half of a frame containing that probe, possibly interchanging their names. At the root every frame has $W_0=W_1=|H|/2$. Indeed the multisets of $h_x$ agree on the two parities by the polynomial argument for a changing projection in the basic bounds.

## A parity-independent lower bound on losses

Consider full trees that query one representative per group. Both the order and the chosen representatives may depend on observations. At each penultimate node the last representative determines the frame for the two child sites. Let $m$ be the number of mixed sites among those two. Assign the node the cost $2m$, with a reduction of one if $m=2$ and the last group has fewer than three members. The reduction is available precisely when at least one spare test is determined by previously observed groups or a prescribed constant. Equivalently, it is fixed across **both** residual parities at the prefix before the last group is read. Looking at a single parity would leave just one residual word and would incorrectly allow the reduction even with three copies of the last group. Let $L$ be the minimum sum of these costs over the regular trees. It depends only on $H$ and the layout of tests. For $d>1$ it obeys the usual optimal recursion over regular first choices.

**Lemma 1.** Either parity incurs at least $L$ losses. If either parity attains $L$ then both do.

For $d=1$ and a regular purchase, one mixed site forces at least three rows, hence at least two losses. Two mixed sites force five or more rows, hence at least four losses. If the last group has three members and there are only four common rows, their words in representative-first order are $010,001,101,110$. Every test splits them evenly. With the residual row added there is no singleton. Thus equality is impossible with two mixed sites, including the case without a reduction. Equality with one mixed site requires exactly three rows in total. Equality with no mixed sites requires at most two. With these sizes the other parity can achieve the same loss by choosing a distinguishing test if needed.

For $d>1$ a regular root reduces both assertions to the children. In particular, equality requires equality in each child. A constant root has the same loss in both arms for any common continuation, since every path then omits a group. It remains to prove the lower bound for that case.

Consider the child agreeing with the constant on the residual rows. Every surviving common row violates the one remaining extra constraint. Its budget is $d-1$. Any continuation can be replaced by $d-1$ regular tests without increasing losses in this child. To see this, at any first nonregular purchase there are $D$ unmeasured groups and $D-1$ purchases left. Here $D\ge2$. This test separates the residual rows from the common rows, since all common rows violate that last constraint. The residual branch necessarily loses all its rows with $D-2$ tests. The common branch uses $D-2$ regular tests as there are no extra tests left. Instead run those same regular tests on the whole node and add one more regular measurement. Each partial leaf with $a$ common rows has exactly two residual rows. Its previous losses, assigning those two residuals to this leaf, were $2+a-[a=1]$. The extra regular measurement puts one residual on each side, costing at most $a+\min(a,2)$ losses. This proves the replacement.

Extend the resulting regular choices by any representative of the last group, and apply them also to the common rows that disagreed with the original root. Each penultimate node of this new tree has zero, one or two common rows agreeing with that root, at most one per child site. Their losses together with the one consistent residual row in the agreeing branch were respectively zero, two or three. Each mixed site needs one of those agreeing common rows. The original constant is still available, so the assigned cost is at most those losses. Taking the minimum proves the lemma.

**Lemma 2.** If $|H|\le n-2$, both arms attain $L$.

Follow a minimizing regular tree up to its penultimate nodes, deferring every single-member group test whose answer is fixed on the currently compatible common rows. Simulate that fixed answer. With no common rows left the residual rows can be identified directly. Otherwise at most $|H|-1$ tests of single-member groups actually split the common rows along a path, so at least $n-1-(|H|-1)\ge2$ have been deferred. The deferred groups do not affect the two spare tests' prescribed values. There are at least three purchases left, counting the last group.

When both sites are mixed and the reduction applies, first read a spare test determined in the sense above. On disagreement, the common rows are identified by the last representative and the other spare. On agreement, read the deferred tests, leaving the last group unmeasured. There is one residual per cell. The two surviving common rows, one per mixed site, share the same cell with one residual, costing three.

Otherwise read the last representative now. Both spare tests are then constant on residual rows. If the site is not mixed, some spare is violated by all its common rows. If it is mixed, either spare leaves exactly one common row on its agreeing side. Ask the chosen spare. On disagreement the other spare suffices. On agreement read all but one deferred coordinate. This costs exactly two losses for a mixed site and zero elsewhere. These choices realize all the assigned costs.

## A projection-weight criterion

We use the function $T$ defined above. It is nondecreasing and increases by at most one per step. We prove the following result by induction on $d$.

**Lemma 3.** If $W_i(F)\le T(n)$ for both parities and every frame, then each arm has optimal loss in $[L,L+1]$. When all groups have one member and no two mixed sites are adjacent, the loss is $L$.

If $H$ is empty or $|H|\le n-2$, the result follows directly or by Lemma 2. In the other cases $2T(n)\ge|H|>n-2$, which implies $n\ge19$ and $T(n)>8$.

The following induction step will be useful. A regular root preserving the minimum $L$ suffices provided either it reads a group with more than one member, or each child contains a positive contribution to both weights in every frame containing that probe. In the former case $n$ stays unchanged. In the latter it drops by one, but each weight also drops by at least one and $T(n)-T(n-1)\le1$. At least one child has at most $|H|/2\le T(n)\le n-3$ common rows and incurs exactly its assigned minimum by Lemma 2. The other child incurs at most one extra loss by induction. In the all-singleton, nonadjacent case the children also have no adjacent mixed sites, so both are exact by induction.

### All groups have one member

There is a fixed set of $M$ mixed sites. A regular tree pairs the vertices into edges at its penultimate level. Thus $L=2M-D$, where $D$ maximizes the number of pairs having both endpoints mixed, over such trees. Fix an optimizing tree and keep track of those $D$ pairs.

If $D\ge2$, take the first split separating these pairs from each other. All previous tests have a common answer on all those endpoints. Move this split to the root and replay the previous tests in their earlier order. On agreement continue as before, and elsewhere complete the tree arbitrarily. No counted pair has been cut, so the root preserves $L$. Each child contains mixed sites of both parities, hence the induction step applies.

If $D=1$, reserve the coordinate along the sole counted edge. Otherwise reserve none. Any nonreserved root preserves $L$, since it leaves that edge intact when present and can be followed by readings of all other coordinates except its direction. Call a weight heavy if it equals $T(d)$. A nonreserved coordinate splitting the support of each heavy weight suffices by the induction step, since a nonheavy weight already fits the smaller threshold. If at most one weight is heavy there is such a coordinate, because at most two units of weight lie at each site.

It remains to treat two heavy weights whose sets of varying coordinates outside the reservation are disjoint. Call these sets $I,J$ and the other nonreserved coordinates $K$. Both $I,J$ have at least two members, since one varying coordinate plus the possible reservation would allow at most four sites and weight eight. If a coordinate of $K$ has different constant values on the two weight supports, it separates them. No mixed site or other multiple site can exist then, since such a site contributes to both weights. Splitting there leaves two small children as above.

Otherwise read the reserved coordinate first if present. The following argument applies in each resulting branch. By complementing coordinates and interchanging the names $I,J$ if necessary, all occupied even sites have support inside $I$ and all occupied odd sites have support inside $J$. Indeed each occupied site contributes to the weight of its own parity, and on $K$ the constant values agree. We can identify each occupied site with two regular tests still available whenever it has multiple common rows, and with at least one otherwise.

* If $K$ is nonempty, read every coordinate of $J$. A nonzero answer pattern determines the odd site. On zero, determine the even site by all but one of $I$ using parity. This leaves at least two coordinates unasked.
* If the origin is empty or has only one common row, the same procedure suffices with $K$ empty. On the even side there is still one unasked coordinate. Any noncentral location has at most one common row, since a multiple site contributes to both heavy weights and must be zero outside the reserved direction. With one possible common row and one residual row, a final distinguishing test suffices.
* If a weight-two word supported on $I$ is absent, ask all coordinates of $I$ except its two positions. A nonzero answer pattern identifies the even side, and reading the rest of $I$ suffices, leaving $J$. An all-zero pattern leaves only the origin on the even side. Reading $J$ distinguishes that point and all remaining odd points.
* Otherwise the origin has at least two common rows and every pair of $I$ is present. Thus $\binom{|I|}{2}+1\le T(d)\le d-r(d)\le\binom{r(d)+1}{2}$, forcing $|I|\le r(d)$. If every unit vector of $J$ were present, the weight containing those sites would be at least $|J|+1$ because the origin contributes to both weights. With a reservation, the other endpoint of the reserved mixed edge in the opposite branch adds at least one more to that same original weight. Since $K$ is empty, the resulting lower bound in either case is $d-|I|+1>T(d)$. Here the endpoints are the respective origins in the two branches, since both belong to both heavy supports. Hence some unit vector of $J$ is missing. Ask all of $J$ except that position. A nonzero pattern determines an odd point by parity. A zero pattern excludes every odd point. The even points then require all but one of $I$.

When a multiple site is isolated this way, its two spare tests and the strategy of Lemma 2 lose at most two rows per mixed site and zero otherwise. A single common row at a site requires only one free regular coordinate. The total is at most $2M=L+D$, as required. If there are no adjacent mixed sites then $D=0$ and the bound is exact.

### At least one group has more than one member

Call a word on the $n$ single-member groups a key if it carries more than $2^{g-1}$ common rows. At a key, every frame contributes positively to both weights. Otherwise all its common words would occupy sites of just one parity with no repeated site, at most $2^{g-1}$ possibilities.

On a branch with no key we can place any chosen multi-member group probe first and achieve zero assigned cost, even after any earlier single-member group measurements. For $g=1$ there is at most one common row per keyless word. For $g=2$ both groups are pairs of copies. Read the chosen probe and then the remaining single-member groups. At most two common rows are left. If they could form a mixed site, one violates the first pair's equality, the other the second pair's. They must disagree on one of the two members of the last group, so take that member as representative. Thus no mixed site remains.

If there are no keys this gives the desired root. Otherwise follow an $L$-minimizing regular tree down the common path of all keys until it either reads a multi-member group or separates keys. Move that test to the root, replaying the preceding single-member tests. If the moved test was not the last one, this preserves the minimum. On agreement the continuation and final pairs are unchanged. Off the path of the keys, zero cost is attainable by the preceding paragraph, even if the moved test selected the first multi-member representative. A split of keys places positive weight of either parity on both sides in every frame, so the induction step applies.

If the moved test was last, $g=1$ and there is only one key. Move that last representative to the root anyway. The children now have only single-member groups, and each has at most one mixed site, at the key. They therefore attain their exact minima by the all-singleton part of the induction. The only possible extra cost from the move is losing the one-unit reduction for the two sites at the key. This completes the induction.

## Conclusion

By Lemmas 1 and 3, either both arms attain $L$ or both have loss $L+1$. Therefore a gap requires $|H|/2>T(n)$. Since $n\ge k-1$ at the root and $|H|$ is even, the claimed bound follows. The constant 10 was chosen to simplify the induction and gives no finite-size optimality claim. The [finite checks](lower_check.py) compare the regular-tree bound and equality case with exact optima for all common subsets in dimensions one and two and samples in dimensions three through seven. A [second enumeration](audit/cost.cpp) also exhausts all 67,108,864 dimension-three cases across the four normalized layouts. These checks allow arbitrary common rows without imposing the profile equations. The [larger conditional checks](audit/large.txt) exercise the induction hypotheses at $n=19$. The general induction is analytic.

## A test of the projection-weight threshold

The abstract condition in Lemma 3 cannot be raised by one uniformly. For any $r\ge10$, let $d=r(r+1)/2+r$. There are two constant flags, $n=d$ and $T(d)=d-r$. Use just the smaller construction from [the first family](construction.md), now with $r+1$ bits in $I$ and $T(d)-1$ in $J$. Thus there is one triple at zero, $T(d)$ singletons from the pairs in $I$, and $T(d)-1$ from the units in $J$. Both weights equal $T(d)+1$. The proof and policy for the smaller construction give losses four and three, so the two parities have different optima. This test concerns the lemma for arbitrary common sets. The triple at zero has no parity counterpart here, so the example is not a matched pair for the main theorem.

Run `python3 -I -S -B tools/extrema/extension/reproduce.py bounds` from the repository root to reproduce the [dimension checks](threshold.txt) and the other checks above. An independent recursion that groups exchangeable coordinates finds losses $(4,3)$ at dimensions 65, 90 and 135 with both weights at $T+1$. Removing one $I$-pair and one $J$-unit makes both weights $T$ and gives losses $(2,2)$. The compressed recursion agrees with direct materialization in dimensions five and nine.
