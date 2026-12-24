# A literal first purchase can cost order 1/k

Fix $k\ge 2$. Use $m=k+3$ unit-cost binary probes, a budget $q=k+1$, a uniform prior and success at singleton leaves. Define $L_T(j)$ as the fewest lost rows when the first probe is $j$, and $L_T=\min_j L_T(j)$. A row is lost if its leaf has size at least two. For equally likely arms, the minimum mean regret from sharing just the first-action distribution is

$$
 R=\frac{D}{2N},\qquad
 D=\min_j \bigl(L_A(j)+L_B(j)\bigr)-L_A-L_B.
$$

All later choices may see the entire table. The formula follows by linearity in the common first-action probabilities.

**Theorem.** At every order $k\ge 2$ there is a pair with identical labeled laws through order $k$, identical cell-size multisets for every indexed subset, and just one changed test $x$. Both versions of $x$ split all old ties and make a strict refinement to distinct words. The two adaptive optima agree. The unique optimal first tests are $y$ in A and $x$ in B. The pairs below give $R\ge 1/(44k)$, with the same regret attainable for the worst arm by a fair coin between $x$ and $y$. Every pair at this width has $R\le 2/(k+3)$. Thus the largest achievable first-action regret is $\Theta(1/k)$.

The [width obstruction](../../docs/minimum.md) gives the exact minimum $k+3$ also for disjoint optimal roots. At width $k+2$ all forced-root optima agree between arms. At width at most $k+1$ one can read the entire menu.

## Upper bound by moving a test

This bound needs no matching. At any width $m\ge q$, pad an optimal tree to $q$ distinct tests on every path. Buy $j$ first, replay its old query for free if reached, and truncate at the budget. Each previously certified row on which the tree queried $j$ still succeeds. Summing the possible lost successes over $j$ counts every previously certified row exactly $m-q$ times. Thus

$$
 \sum_j (L_T(j)-L_T)\le(m-q)(N-L_T),
 \quad R\le\frac{m-q}{m}.
$$

This rules out constant regret from sharing the first test at the minimum width. The two unrestricted optimal values can still have a constant gap in other constructions.

## Common form of all examples

Put $r=k-1$, so $q=r+2$. The regular coordinates are $x,y,z_0,\ldots,z_{r-1}$. Write $\pi$ for parity. Two further tests $u,v$ are flags. Use the letters $a,b,c$ for flag patterns $10,01,11$ respectively, in that order. A site means one regular word. A letter at a site adds one **common** row with those flags to both arms. The remaining rows in arm $\theta=0,1$ (A,B) consist of **all** regular words of parity $\theta$ with flags $00$. Align these parity rows by $y,z$ and the common rows identically. Only $x$ changes.

All subsets omitting a regular coordinate agree with labels, by parity. This covers every subset of at most $k$. If all regular probes are measured, only cells with zero on the observed flags can differ. To prove equality of their size multisets, it suffices to pair the occupied common sites across parities with equal letter sets. The numbers of unoccupied sites also agree. Each such pair receives one extra row on opposite sides in the two arms, preserving the multiset. We use this argument for the general construction. The five small cases are checked directly.

## A local calculation

A center at $z=0$ contributes these common rows.

| $xy$ | At $z=0$ | At each unit vector $z=e_j$ |
| --- | --- | --- |
| 00 | empty | empty |
| 10 | $a,b,c$ | $c$ |
| 01 | $a,c$ | $c$ |
| 11 | $c$ | empty |

Call this set of common rows a core. With just this core and the parity rows, the losses forced by $x,y$ are $(7,6)$ in A and $(6,7)$ in B. Either flag costs at least seven losses. Every $z_j$ costs at least six.

### The two regular roots

Consider $d\ge1$ remaining regular bits and $d$ purchases. Center the regular cube at zero, put either $a,c$ or $a,b,c$ there, and put $c$ at every unit (full) or all but one (punctured). Let $\delta$ be the residual parity relative to this center. The exact losses are

| Center | Full, $\delta=0,1$ | Punctured, $\delta=0,1$ |
| --- | --- | --- |
| $a,c$ | $3,3$ | $2,2$ |
| $a,b,c$ | $4,5$ | $4,3$ |

At $d=1$ inspect the splits of the at most five rows on the three available tests. A regular first test at $d>1$ keeps the same form in the zero child, becoming full if it tested the missing unit. The other child can identify everything by a flag and all but one remaining regular bit. Asking present units until just one regular bit remains attains the table.

For the flag bounds use this elementary fact. A row with $p$ neighbors differing from it in $p$ different single coordinates retains at least $p-h$ of those neighbors after $h$ further tests. A purchase of $u$ leaves the center $c$ on its positive branch with neighbors at all present units and also $a$, differing in $v$. With $d-1$ purchases left this loses at least three rows in the full case and two in the punctured case. When $b$ is present the negative branch exceeds its $2^{d-1}$ leaves by one row and loses at least two more. With $a,b,c$ the argument for $v$ is symmetric. With $a,c$, a purchase of $v$ puts $a$ with all the parity rows for at least two losses. In the full case the positive branch also loses at least two, since separating $c$ from its units needs $d$ tests. This proves the table by induction.

After $x$, the zero child has a punctured $a,c$ center and the one child a full $a,b,c$ center. After $y$, the zero child has a punctured $a,b,c$ center and the one child a full $a,c$ center. Each center is at an odd site, so $\delta=1-\theta$. The claimed forced values follow. In particular, after either root one can read all $z$ and optimize the final purchase separately in each cell.

### A useful normal form after a flag

This argument works with arbitrary common rows of types $a,b,c$. Complete the tree to budget with distinct probes per path. At any first flag, consider its zero child. A tree with no greater loss can read only regular bits thereafter in this child. Indeed, if the second flag would be bought while $d\ge2$ regular bits remain, the remaining budget is $d-1$. The second flag separates the parity rows from all remaining common rows. Each parity row must be lost with just $d-2$ further tests. Run the common branch's $d-2$ regular tests on the entire cell instead and read one extra regular bit. Each leaf of those $d-2$ tests contains two parity rows and some number $w$ of common rows. The original losses charged to it were $2+w-[w=1]$. The extra regular bit separates the two parity rows and loses at most $w+\min(w,2)$, no more. This replacement preserves the first probe.

In particular, after the zero answer to a first flag the resulting terminal cells each contain exactly one parity row. Their regular words are restricted to the endpoints of a cube edge.

### The two flag roots

Let $P,Q$ be the $c$ rows at $xy=10,01$ and $z=0$, respectively. The row $c$ at $11,0$ is their common neighbor.

* After $u=0$ the parity rows plus $b$ exceed capacity and lose at least two. After $u=1$, each of $P,Q$ has $q$ single-coordinate neighbors, one on each $z$ coordinate, one on $v$, and the common neighbor. There are $q-1$ purchases. If $x$ or $y$ separates $P,Q$, the separating test misses the neighbor list of one of them, so their two distinct leaves lose at least three and two. Otherwise their joint leaf contains the common neighbor. Omitting any of $v,z_0,\ldots,z_{r-1}$ adds two more rows to that leaf. If all were asked, the opposite outcome of the final test leaves its two corresponding neighbors together. Thus this branch loses at least five.
* After $v=0$ the two $a$ rows are at distance two. By the normal form they collide with parity rows on distinct edges, losing at least four. After $v=1$, $P$ has $q$ single-coordinate neighbors including $b$ and $Q$ has $q-1$. Separating on $x$ costs at least three at $P$, since $x$ misses its list. Separating on $y$ costs at least two at each, since $y$ misses the list of $Q$. Without separation the common neighbor stays with both. This branch loses at least three.

Finally, any first $z_j$ leaves the same core in dimension one less on its zero branch, giving the lower bound six by induction starting with no $z$ coordinates. This completes the local calculation.

For a center $w$ translate the core by $z\mapsto z\oplus w$ and also swap $x,y$ if $\pi(w)=1$. Translation by an odd vector interchanges the local arm parities. The swap restores the same preferred root in each arm. Every such core contains a common $c$ pair at $xy=01,11$ with $z=w$, giving an old tie split by $x$.

## Many cores and an obstruction for every other bit

Assume $k\ge7$, so $r\ge6$. Use

$$
 h=\lceil\log_2(r+1)\rceil,\qquad C=2^{r-2-h},\qquad E=2^{r-3}.
$$

Partition $z$ into two ordered blocks of lengths $\lfloor r/2\rfloor,\lceil r/2\rceil$ named 0 and 1. Both have length at least three.

**Centers.** Fix the first bit of each block to one. Label the remaining $r-2$ coordinates by distinct nonzero $h$-bit vectors, including all unit vectors and the sum of the first two units. This is possible since $h+1\le r-2\le 2^h-1$. Use the $C$ words whose selected labels sum to zero modulo two. The unit labels give rank $h$. No two centers differ in fewer than three positions. Toggling the coordinates with the first two unit labels and their sum pairs the centers across parities. Place a translated core at each center, with the swap just specified. Their radius-one neighborhoods are disjoint. Matching across parities follows by pairing the cores, translating $z$ and swapping $x,y$.

**Extra rows.** For each $\beta=0,1$, place the following sites at $x=y=\beta$. Use block $\beta$ as the marker and the other block as the payload. Write $p,s$ for their respective lengths. A marker is eligible if its first bit is zero and its parity is even. Enumerate those $2^{p-2}$ markers in any fixed order from index $i=0$. For marker $i$, let $j_0,j_1,\sigma$ be payload positions $2i,2i+1,2i+2$ modulo $s$.

For each value $\ell$ of bit $\sigma$, and every even pattern on the $s-2$ payload bits other than $\sigma,j_\ell$, place both letters $a,b$ at **both** endpoints obtained by varying $j_\ell$. Each designated edge adds four common rows and pairs its endpoints across parities. The eligible marker excludes all centers. At a neighbor of a center there are only core sites with $x\ne y$, so common sites of the two types never coincide.

There are $2^{p-2}\cdot2\cdot2^{s-3}=2^{r-4}$ designated edges per side, hence $E$ in total. Each $z$ direction occurs as a designated edge direction at least

$$
 \left\lfloor\frac{2^{p-1}}s\right\rfloor 2^{s-3}
 \ \ge\ 2^{p-h}2^{s-3}=C/2
$$

times, using its own payload block. Indeed $s\le2^{h-1}$ and $p\ge h$ for $r\ge6$.

**Induced edges.** The graph on the extra sites joining words at Hamming distance one is a disjoint union of four-vertex paths. Different sides differ on $x,y$. Different eligible markers on the same side differ in at least two bits. At fixed marker and bit $\sigma$, the parity restriction permits adjacency only along the designated direction. Fixing every remaining bit outside $j_0,j_1,\sigma$ gives two designated edges. They have exactly one cross edge in direction $\sigma$, because the first requires one value of $j_1$ and the second one value of $j_0$. Thus each component has a unique perfect matching, the two designated edges. Cutting any one of them reduces the maximum matching size there by one.

## Why the losses add

Normalize the tree after every first flag as above. Restrict it in turn to each core with **all** the parity rows. Each restriction is a feasible tree with the same first purchase. Although these restrictions reuse the parity rows, their losses plus the following charges for extra sites are bounded by the losses in the original normalized tree.

* On a leaf with no flag, all regular bits have been read. At most one core or one extra site can contribute common rows. The parity row alone, if present, costs zero in every other restriction. An extra site with both $a,b$ loses at least two.
* On the positive branch of a first flag there are no parity rows. Core losses add as lower bounds by disjointness of their common rows. We need no charge for extra sites there.
* On the zero branch of a first flag each leaf has one parity row and uses a regular edge. Common survivors have letter $a$ or $b$. Survivors from different cores cannot meet since their centers are at distance at least three. Nor can a core survivor meet an extra site, since they differ in $x,y$ on one bit and on at least one bit of $z$. Only one restricted core can lose at that leaf. An extra site there contributes exactly one common survivor. One such site costs two losses, and two cost three.

Each extra site takes a single path up to the first flag, if any. It is charged at least two losses, with a one-row discount only for a pair of adjacent extra sites grouped in a single leaf. These discounts form a matching. There are $2E$ extra sites and at most $E$ discounts, so they cost at least $3E$. After forcing $z_j$ first the two endpoints of every designated edge in direction $j$ have already separated. Each lies in a different four-vertex path from the other designated edges in that direction. At least $C/2$ discounts are lost.

Writing $L=6C+3E$, the lower bounds now follow.

| First test | A | B |
| --- | ---: | ---: |
| $x$ | $L+C$ | $L$ |
| $y$ | $L$ | $L+C$ |
| Any $z_j$ | $L+C/2$ | $L+C/2$ |
| $u$ or $v$ | $L+C$ | $L+C$ |

## Trees attaining both x and y bounds

Buy the chosen root $x$ or $y$. On answer $\beta$, read its entire marker block.

**Ineligible marker.** There are no extra sites. Read the remaining $z$ bits. At a center optimize the last purchase as in the local calculation. At a neighbor, at most one common row $c$ remains, which $u$ separates from the single parity row. All other cells already have one row. This realizes the core scores. On eligible markers the core rows can only be neighbors, which will also be identified.

**Eligible marker.** Buy $u$, leaving $s$ purchases. Every remaining extra site has $x=y=\beta$. A possible core neighbor has $x\ne y$.

* On zero there are parity rows and one $b$ row at every extra site. Read the other coordinate of $x,y$, the payload selector bit $\sigma$ and all remaining payload bits except its selected direction $j_\ell$. Every designated edge contributes a triple containing its two $b$ rows and the sole compatible parity row. There are no other losses.
* On one read the other coordinate of $x,y$. On equality identify each extra $a$ row by the selector and all payload coordinates except one parity-determined bit outside the selector and selected direction. Such a bit exists since $s\ge3$. On inequality only $c$ neighbors remain. Their centers must differ from this marker exactly in its first bit, because the first bit is zero here and one at every center. They share a center marker, so their payloads differ in at least three bits. Reading any $s-1$ payload coordinates identifies them.

Thus the bounds in the first two lines are equalities. Both arms have unique optimal roots. The best common first action loses $D=C$ rows across the two arms. A fair mixture of $x,y$ achieves the same normalized loss in each arm, proving the minimax claim. The total number of rows per arm and the mean regret are

$$
 N=2^k+(2r+6)C+4E,
 \qquad R=\frac{C}{2N}=\frac1{20\cdot2^h+4r+12}\ge\frac1{44k}.
$$

The inequality uses $2^h\le2r$. These pairs also have a strict adaptive advantage in **both** arms. If a fixed subset attained an adaptive optimum in one arm, its score would be optimal in the other by profile matching and equal adaptive optima. Any of its probes could start both trees.

## The five remaining orders

Encode a word from least significant bit upward as $x,y,z_0,\ldots,z_{r-1},u,v$. At $k=2,3$ use the following common words and the same parity rows as above.

| $k$ | Common words in decimal |
| ---: | --- |
| 2 | 9, 14, 17, 22, 25, 27, 30, 31 |
| 3 | 16, 18, 21, 24, 25, 30, 42, 45, 50, 53 |

These rearrange the [finite witnesses](../../tools/extrema/README.md). From the 12-row and 18-row support integers, read original coordinates in order $(0,1,4,2,3)$ and $(0,2,1,5,3,4)$ respectively. Both can use $x$ as the changed column.

For $k=4,5,6$ use two cores at zero and the specified odd center. A tuple $(\beta,w,j)$ adds $a,b$ at each endpoint with $x=y=\beta$ and $z=w,w\oplus2^j$.

| $k$ | Odd center in decimal | Added edges |
| ---: | ---: | --- |
| 4 | 7 | $(0,2,2),(1,2,2)$ |
| 5 | 13 | $(0,3,2),(0,2,3),(1,4,0),(1,8,1)$ |
| 6 | 31 | $(0,1,2),(0,2,3),(0,9,4),(1,4,0),(1,8,1)$ |

The following finite calculation completes the theorem. At every partial assignment with at least three unasked coordinates, optimize by minimizing the sum of the two child losses over all unasked coordinates. At two unasked coordinates, charge the cell size if at least two and zero otherwise. This exhausts the budget because $m=q+2$. Each fixed root only omits the outer minimization. Both [the ternary-state checker](direct.cpp) and [the native Oracle check](check.py) give the following losses.

| $k$ | $N$ | A forced losses | B forced losses | $R$ |
| ---: | ---: | --- | --- | ---: |
| 2 | 12 | 7,6,7,7,7 | 6,7,7,7,7 | $1/24$ |
| 3 | 18 | 4,3,4,4,6,10 | 3,4,4,4,6,10 | $1/36$ |
| 4 | 48 | 24,23,24,24,25,24,25 | 23,24,24,24,25,24,25 | $1/96$ |
| 5 | 76 | 26,24,25,30,25,25,26,26 | 24,26,25,29,25,25,26,26 | $1/76$ |
| 6 | 116 | 29,27,28,28,28,28,28,29,29 | 27,29,28,28,28,28,28,29,29 | $1/116$ |

## Reproduction

From this directory run the following commands.

~~~sh
mkdir -p ../../work/opening-check
c++ -O3 -std=c++17 -Wall -Wextra -pedantic direct.cpp -o ../../work/opening-check/direct
python3 -I -S -B check.py --direct ../../work/opening-check/direct --through 12 --oracle 7 --replay 14
~~~

The [generator](../../probefork/openings.py) returns row-aligned supports. The [saved run](results.txt) checks every labeled law of the required orders, every indexed profile, old ties, complete resolution, all forced losses and the fixed optimum through $k=12$. The C++ implementation computes all partial assignments on the full cube. The Python comparison through $k=7$ directly projects the rows and uses the repository Oracle. The replay through $k=14$ checks both roots in both arms on every row, tests consistency of each action with the observed history, and checks the induced paths on the extra sites. The large-order result follows from the argument above. The finite evidence makes no claim of row minimality or extremal constants.



## Independent verification

Run from this directory after the preceding check.

~~~sh
c++ -O3 -std=c++17 -Wall -Wextra -pedantic forced.cpp -o ../../work/opening-check/forced
python3 -I -S -B independent.py
python3 -I -S -B arithmetic.py
~~~

The [second solver](forced.cpp) works upward from all subsets of a three-bit suffix, using two layers at a time. The [checker](independent.py) constructs the support from its own membership rules. It verifies the exact losses through order 14, replays the specified policies through order 17 and tests alternative valid layouts. [Raw columns](independent.txt) contain the order, the number of hypotheses, the optimal fixed loss and both vectors of forced losses. The two solvers agree in every field through order 12. The [first solver's raw output](direct.txt) uses the same column order and basis labeling. A development log used a different coordinate permutation and different labels for some larger orders. It has been superseded by output from this generator.

## Run a physical pair

`python -m probefork construct opening --order 3` writes a family with two aperture-mask configurations and an additional, resolution-preserving control. The construction puts the changed reading **last** for consistency with the other examples. Thus original bit $y$ has index zero and $x$ has index $k+2$. Use `--device circuit` to switch to the parity-syndrome implementation. The grating option accommodates larger widths. Exact solving can become expensive as the order grows.
