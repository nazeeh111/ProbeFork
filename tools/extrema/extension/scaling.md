# How many rows are needed to separate adaptive certification values?

Let $k\ge2$, $q=k+1$, and impose the minimum menu width $m=k+3=q+2$. Both binary response tables have distinct full words, a uniform prior on the same number of rows, and all but one column in common. The changed column strictly refines the common old partition in both tables. The labeled laws agree through order $k$, and every indexed subset has the same cell-size multiset. The budget is $q$ tests. Let $n_k$ minimize the row count for different optimal certification probabilities. Let $b_k$ require in addition that adaptivity strictly improves certification over the best fixed subset in one arm only.

**Theorem.** Both row minima equal $2^k+\Theta(k)$ as $k$ grows. More precisely, for $k\ge4$,
$$
2^k+2\left\lceil\frac{k+4}{2}\right\rceil
\ \le\ n_k\ \le\ b_k\ \le\ 2^k+2k+6.
$$
The lower bound holds also at $k=2,3$, where the [earlier finite results](../README.md) give $(n_2,b_2)=(10,10)$ and $(n_3,b_3)=(16,18)$. The lower bound concerns the minimum width. The construction below separates **counts by one**, hence probabilities by $1/N$. The [sharper bounds](asymptotic.md) improve both sides at large orders, and the [order-four certificate](fourth.md) settles the first remaining finite case.

## Construction giving the upper bound

Use $q$ regular coordinates $x_1,\ldots,x_q$ and two flags $u,v$. Write $e_i$ for the $i$th unit vector, $t=e_1+e_2+e_3$, and let $s$ range over the $q-1$ sums of three cyclically consecutive unit vectors on indices $2,\ldots,q$. These triples are distinct for $q\ge5$. Additions below are binary. In arm $\theta\in\{0,1\}$ include these words.

| Locations $x$ | Flag words $uv$ at each location |
| --- | --- |
| Every $x$ of parity $\theta$ | 00 |
| $0$ and $t$ | 10 and 01 |
| $e_i$ for each $1\le i\le q$ | 11 |
| $e_2+e_4$ and every $e_1+s$ | 11 |

There are $N=2^{q-1}+2q+4$ distinct words. The changed probe is $x_4$. Align the 00 rows by all regular coordinates except $x_4$, and align the others identically. The 11 rows at $e_2$ and $e_2+e_4$ agree on all old columns and separate under $x_4$.

Omitting any regular probe makes the labeled laws identical, including any flags in the subset. When all regular probes are present, only the cell containing the potential 00 row at each $x$ can change. With neither flag observed, the common rows in those cells have multiplicities two at one even and one odd location, and one at $q$ even and $q$ odd locations. With just $u$ or just $v$ observed, only one common row at each of $0,t$ can share such a cell. With both flags observed no common row can do so. The profiles therefore agree in every case.

**Exact optima.** At depth $q$ the two arms lose respectively five and six rows. The best fixed subset loses six in both. A loss counts a row ending in a nonsingleton cell.

### Lower bound on losses

Removing rows cannot increase a fixed tree's losses. A single nonsingleton leaf costs at least two. Use the following three smaller tables in dimensions $d$.

1. The parity rows with flags 00 and two rows 10, 01 at one location lose at least two rows under $d$ tests. A first flag leaves $2^{d-1}$ parity rows plus one other row in its zero branch, exceeding the remaining leaf capacity. A regular first test reduces to the same assertion in the child containing the two rows. At $d=1$ three rows exceed two leaves.
2. Include the parity rows in dimension $d$, the two rows 10, 01 at zero and the 11 row at each unit vector. This table loses at least $3+\theta$ rows under $d$ tests. At $d=1$ the unique regular split is 3 against 1 for $\theta=0$ and 2 against 2 for $\theta=1$, and the flag splits are balanced. A regular first purchase leaves the same table of dimension $d-1$ on its zero branch. For a flag first, the zero branch loses at least two by the capacity argument. The positive branch contains one row at zero and all $d$ unit vectors. The other flag separates the center from all units. These rows cannot be identified in $d-1$ probes. On the center path, after $j$ regular zeros, using the other flag leaves $d-j$ units with only $d-j-2$ more tests. Distinguishing units by coordinates needs $d-j-1$. If the other flag is never used, at least one unit survives with the center. This branch also loses at least two.
3. Add the two rows 10, 01 at any location of weight three to the preceding table. Losses are at least $5+\theta$. If a regular test has value one at the second location, its zero branch contains table 2 and its one branch contains table 1. Otherwise the zero branch contains table 3 in one lower dimension. The descent ends by dimension three. For a first flag test, the positive branch loses at least two by the proof for table 2. The zero branch has all parity rows plus two rows with the other flag set at locations at distance three. It loses at least four. Indeed, before a coordinate distinguishing these locations is used, any queried regular bit restricts both to the same child and preserves distance three. Querying the other flag at this point leaves at least four parity rows with one too few purchases to identify any of them. Querying a distinguishing coordinate gives two children each containing a full parity class and one extra row beyond its leaf capacity, costing at least two in each.

Our table contains table 3. Hence at least five rows are lost in arm zero and at least six in arm one.

### Policies attaining the bounds

Ask $x_1$. On one, ask $v$ and read $x_3,\ldots,x_q$. On $v=0$ exactly one extra row at $t$ collides with a parity row. On $v=1$ the locations after deleting $x_1,x_2$ are zero, a unit vector, and the distinct projected triples. Their weights and the odd parity of each original triple ensure distinctness. This whole branch loses two rows.

On $x_1=0$ ask $x_2$. On one, ask $u$. The positives at $e_2$ and $e_2+e_4$ are separated by $x_4$, and the negatives are identified by all but one remaining regular bit. On $x_1=x_2=0$, the remaining table is table 2. Read regular bits in order. If the first one arrives before the last regular test, a flag separates its sole possible unit row from the parity rows, which need all but one of the remaining regular bits. The last regular test on the all-zero prefix gives exactly the base case of table 2, losing $3+\theta$. This proves the adaptive scores.

For a fixed subset read $v,x_2,\ldots,x_q$. Among the negatives the two 10 rows each collide with a different parity row. Among the positives the 01 row at zero collides with the 11 row at $e_1$. No other collisions occur. In particular, the two weight-two projections $e_2+e_3$ and $e_2+e_4$ differ, and each cyclic triple has weight three. Six is optimal since the profiles match and even adaptive play loses at least six in arm one.

## Lower bound and the obstruction to a sparse lift

Cancel all common complete words. For an old word $x$ let $\Delta(x)$ be the difference in counts of new-bit ones. Since the old columns agree and each full word is unique, $\Delta$ is $0,\pm1$. Its support consists of old words appearing exactly once in either table, with opposite new bits. Denote its size by $V$ and the number of common complete words by $C$, so $N=V+C$. A nontrivial gap requires $V>0$. Also $N$ is even. On a smallest unequal labeled projection, differences alternate with constant nonzero magnitude $d$ by summing along each bit. Writing $h_w$ for the smaller count at word $w$, equal profiles imply
$$
(t^d-1)\Big(\sum_{w\text{ positive}} t^{h_w}-
\sum_{w\text{ negative}} t^{h_w}\Big)=0.
$$
Thus the two multisets of minima are equal. The projection has at least two coordinates, so $N$ is even. As $V$ is even by the new-bit marginal, so is $C$. Strict refinement forces a doubleton old word among the common rows. If $C=2$, swapping the output labels of the upgraded test interchanges the two complete supports. Hence a gap requires $C\ge4$.

### Small signed changes

The signed function $\Delta$ sums to zero on every old projection of size less than $k$. If its smallest nonzero projection has size $s$, its projected entries alternate with constant nonzero magnitude. Thus $V\ge2^s\ge 2^k$. The following short argument gives the small-volume dichotomy needed here, at old width $k+2$.

Suppose $V<2^k+2^{k-1}$. Then $s=k$, and the alternating magnitude is one. Use this projection as the first $k$ old coordinates $y$, and write $a,b$ for the remaining two old bits. Normalize each $y$-fiber by multiplying its signed counts by the sign of the alternating projection. Its total is now one. Fewer than $2^{k-2}$ fibers have more than one support word, since every such fiber consumes at least two additional words.

Let $g_a,g_b,g_{ab}$ be the resulting signed fiber moments of $a,b,ab$. As functions of $y$, the first two have multilinear degree at most one and the third at most two. Indeed, before normalization each moment of degree $j$ has zero coefficient on every parity character of size less than $k-j$, by the projection conditions. Multiplication by the full parity interchanges each character with its complement. On all one-word fibers $g_a(g_a-1), g_b(g_b-1), g_{ab}-g_a g_b$ vanish. Each has multilinear degree at most two. A nonzero polynomial of degree at most two on the Boolean cube is nonzero at least $2^{k-2}$ times, since fixing the complement of a highest-degree monomial leaves that coefficient intact. All three identities therefore hold everywhere. They uniquely determine the signed measure on two bits as a unit point mass. Consequently $V=2^k$. Moreover each extra bit is a Boolean-valued affine function, hence a constant or a coordinate, possibly complemented.

In the other case $V\ge2^k+2^{k-1}$, the bound $C\ge4$ already gives $N\ge2^k+k+4$. It remains to study $V=2^k$.

### Why too few common rows prevent a gap

After complementing labels as needed, the residual rows in the minimum-volume case have $q=k+1$ regular coordinates with fixed parity, one parity in either arm. The two additional tests are constants or copies of regular coordinates on these rows. Neither extra test can copy the changed coordinate, since its old response would then determine that coordinate on the changing rows. Group together tests that read the same regular coordinate on the residual rows. A path's tests are called independent here if they use at most one from each group and no constants. A full depth-$q$ path that ceases to be independent has identical cell sizes in both arms, since it omits a regular coordinate and cannot detect the parity. Conversely a full independent path fixes a word $w$ on a selected set of $q$ representatives. At this word there are at most three common rows, since one of its four possible extensions is used by a residual row in one arm. For each such selection, the multisets of common multiplicities on the even and odd words agree by the same polynomial argument above.

Suppose $C\le q+2$. We convert any tree in arm A into a tree in arm B with at most as many losses. Complete it to depth $q$ without repeating a test on a path. Simulate its choices while the prefix is independent. Whenever the next independent probe is constant on the common rows compatible with the simulated prefix, postpone buying it and simulate that common answer. Buy other independent probes normally. Each actual purchase at this stage discards at least one compatible common row. The common rows following the actual and simulated histories agree throughout.

If the next test would break independence, first buy all postponed tests. An answer disagreeing with the simulation leaves only residual rows. They are fully identifiable by filling out the independent prefix to $q-1$ distinct groups. On agreement replay the original continuation. Every full path there breaks independence, so the original losses in that subtree are reproduced exactly.

Otherwise the simulated tree reaches the last independent choice. Consider first a penultimate node with no postponements where this last test splits the compatible common rows into two nonempty parts. If the parts are both singletons, the optimal final score agrees since the total size is three. If both have size at least two the original test certifies nothing. The remaining possibility has multiplicities $1,h$ with $h\ge2$. The projected profile requires a second word of multiplicity $h$ outside this node. Its rows all left the path together at some earlier test. Each of the other $q-2$ earlier tests discarded at least one row. This requires $C\ge1+h+h+q-2\ge q+3$, a contradiction.

In every other fully independent case, continue the simulation to its leaf, postponing the last purchase too if constant on the common rows. Let $j\ge1$ be the number postponed, and $h\le3$ the number of common rows here. The actual branch now contains $2^{j-1}$ residual rows and those $h$ common rows, with $j$ purchases left.

* For $h\le2$, read $j-1$ postponed probes. Any disagreement gives a pure residual branch with enough budget. The all-agreeing cell contains one residual and $h$ common rows. If $h=1$ it is fully distinguishable in one purchase. If $h=2$ we can lose only two rows, already lost in the original leaf.
* For $h=3$ we must have $j\ge2$. Otherwise $q-1$ actual purchases each discarded a common row, and one discarded at least three together by the required opposite-parity match of multiplicity three. This forces $C\ge 3+3+q-2=q+4$. Read $j-2$ postponed probes. The all-agreeing cell has five distinct rows, from which two probes always certify at least two. A split 2 against 3 suffices. If every nonconstant split is 1 against 4, isolate one row and use another nonconstant test on the remaining four to isolate a second. Thus at most three rows are lost, already lost in the original leaf.

The comparisons charge disjoint simulated subtrees, and all omitted branches add no losses. Reversing the arms proves equality. Hence $C\ge q+3=k+4$ when the optimum differs, and evenness gives the stated rounding.

### A fixed common background at one auxiliary word

In the sparse lift, only the changed rows acquire all auxiliary words $z$ and the new bit is masked by their parity. The common rows have $z=0$ and keep their old outcomes. Subsets omitting an auxiliary coordinate have identical labeled counts by cancellation. On subsets containing all auxiliary coordinates, the zero slice has the seed profiles and every other slice has only changed rows, whose two supports are interchanged by flipping the new bit. On each pure slice the low-order labeled counts agree by subtracting the shared counts from the seed laws. See [the sparse construction](sparse.md) for the resulting order and stabilization rule.

For a minimum-volume seed the preceding simulation proves **equality of adaptive optima as soon as at least two auxiliary coordinates are added**, for any size of the fixed background. Each auxiliary coordinate is a singleton group, constant on all common rows. Any complete independent path therefore postpones at least two purchases. This removes both exceptional counting cases in the proof. One extra coordinate does not suffice for this general obstruction. The 22-row seed with support masks 4021742809 and 4021939414 has optimal counts 2 and 1. Adding one sparse auxiliary bit gives 26 rows and counts 9 and 10. Adding two gives 34 rows and counts 26 and 26. The argument for two or more sparse bits uses the minimum volume of the changed rows.

## Checks

Run `python3 -I -S -B tools/extrema/extension/reproduce.py bounds` from the repository root. The [first check](star.py) directly verifies all profiles and laws, forced-root counts and fixed optima through order eight. The [second](verify.py) replays the constructive policies through order twelve and checks the repository Oracle through order seven. The [sparse program](sparse.py) separately uses a dynamic program over the number of unasked auxiliary bits on the earlier finite witnesses. Run `python3 -I -S -B tools/extrema/extension/reproduce.py sparse` for those checks.
