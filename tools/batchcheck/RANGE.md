# The sharp range when only one batch is uncertain

Fix $h\ge3$ binary purchases, uniform distinct response words and a designated $h$-batch $J$. Give all labeled count tables through $h$ purchases except the table on $J$. For $J$ give the total number $F$ of singleton words. An additional winner projection can only decrease the uncertainty. Write $H=2^h$, $f=\lfloor H/3\rfloor$ and $N$ for the population in each setting. The scalar value $V$ is the maximum number of names a depth-$h$ adaptive tree can identify. Let $D$ be its range across instruments consistent with the given data.

With at least two spare tests, the largest possible probability range $D/N$ is as follows. Each row conditions on at least the indicated number of distinct **count tables on $J$**. Several tables can give the same scalar value.

| Distinct count tables | Maximum probability range |
| --- | --- |
| Two, $h=3$ | $2/13$ |
| Two, even $h\ge4$ | $f/(5f+2)$ |
| Two, odd $h\ge5$ | $f/(5f+1)$ |
| Three, any $h\ge3$ | $f/(3H-4f)$ |
| Four, any $h\ge3$ | $1/8$ |

All optima admit a single changed test by name at width $h+2$, and extra tests can be constant. With fewer tests the scalar is determined. Each two-table example below has exactly two compatible count tables on $J$. The three-table construction gives three distinct scalar values at every even budget, and gives this range with two distinct scalar values at odd budgets. Four distinct scalar values have the sharper width condition described in [the width proof](NARROW.md).

Thus with two or three tables the supremum over budgets is **one fifth, never attained**. This remains the supremum if we insist on two or three different scalar optima, respectively. It also remains the supremum at every **fixed** order of reporting winners' readings as the budget grows. For four tables the sharp bound is **one eighth**.

## Comparing two trees

Choose two compatible tables $A,B$ with $V_A-V_B=D>0$. Their counts on $J$ differ by a nonzero integer $s$ times the full parity sign. This follows by summing across each edge, since the $(h-1)$-way counts agree. By reversing one bit if needed let $B$ have $s>0$ more at every even vertex of the primary cube $J$ and $s$ fewer at every odd vertex. The two winner sets are disjoint.

Pad an optimal tree on $A$ to $h$ distinct tests on every path. Run the same tree on $B$, reoptimizing its last test on each history. Any last cell of size at most three has the same optimal count on both sides, namely $0,1,2,1$ for sizes $0,1,2,3$. Every proposed final test except a completion of $J$ has known yield. Thus a loss requires a cell of size at least four, reached by reading $h-1$ primary bits, where the last primary test isolates one name on $A$ and **no test** can isolate anyone on $B$. Each such cell contributes one unit of loss. Write $q$ for their number. They form disjoint edges of the primary cube since their paths diverge on primary readings.

Each of these edges contains one $A$ winner, zero $B$ winners and one word that wins on neither table. They contain at least four names apiece. All $F$ winners of $B$ lie elsewhere. Hence
$$
 D\le q\le F,\qquad H\ge 2F+q,\qquad N\ge4q+F.
$$
In particular $D/N\le1/5$. This argument uses the full counts on the other $h$-batches and need not hold when only their winner reports agree.

## Refining the two-table bound

If $s\ge3$, the $A$ winners must be even and the $B$ winners odd. Summing the $A$ counts on even vertices, the $B$ counts on odd vertices and the shift on the odd vertices gives $N\ge sH/2+2F\ge 13q/2$. If $s=2$, on each losing edge the even counts in $(A,B)$ are $(1,3)$ and the odd counts $(y+2,y)$. Here $y\ne1$ and the total is at least four, so $y\ge2$. The $q$ edges need at least five names apiece. In addition every odd endpoint of such an edge is a nonwinner on both sides with minimum count at least two. Thus $N\ge5q+F$ and $N\ge H+2F+2q$. The former gives $D/N\le1/6$. At $h=3$, $q\le2$ and the latter gives $D/N\le q/(8+4q)\le1/8$.

Suppose $s=1$. Put $x=F-q$ and $y=H-2F-q$. Off the $q$ edges there are $F$ winners on $B$, another $x$ winners only on $A$, and $y$ vertices with no singleton on either table. At any of the last $y$ vertices, the $B$ count must be at least two, since zero there would imply a singleton on $A$. Thus
$$
 H=3q+2x+y,\qquad N\ge 5q+x+2y.
$$
For $H\equiv 1$ modulo three we need $x+2y\ge2$, and for $H\equiv 2$ we need $x+2y\ge1$. Use $q\le f$ to obtain the claimed even and odd bounds.

### The smaller cube at three purchases

Here $H=8$ and $q\le2$. To beat $2/13$ requires $D=2$ and $N\le12$, since $q=1$ would give the stronger mass bound below. If $q=1$, then $2x+y=5$ and $N\ge9$. If $q=2$ and $N<13$, then $x=1,y=0$ and $F=3$. We rule out $D=2$ in this case.

The extra $A$ winner off the two edges must have $B$ count zero. Its only other possible count is two, already too expensive. All cases outside the two edges have total mass three. Thus $V_A\le2+3=5$ using the original tree. To have $D=2$ we need $V_B=3$.

On a losing edge either the $B$ counts in even, odd order are $(2,b)$ with $b\ge2$, or they are $(b,0)$ with $b\ge4$. These possibilities follow by asking which endpoint is a singleton on $A$. In the first case some even vertex has two names on $B$. It has an adjacent odd vertex of count zero. Indeed with two first-kind edges, both even vertices of mass two would need to be nonadjacent to the same odd zero to avoid this, while an odd vertex has only one even nonneighbor. With one second-kind edge there are two odd zeros, so the same conclusion follows for the one even vertex of mass two. A tree buying $J$ can therefore gain two more on $B$ by replacing its last purchase on that edge with a test separating the two surviving names. Neither was a $J$ winner. This contradicts $V_B=3$.

If both edges are of the second kind, the groups at their even endpoints have sizes four and at most five, choosing the smaller group first in this description. Begin with a primary bit separating their endpoints. With two further purchases on either branch, ignoring the three outside names, all four members of a group of four can be identified. Every splitting test is balanced there by the losing-edge condition, and each pair can be separated. In a group of five any splitter divides the group two against three, allowing at least three successes. Reinstating three outside names can spoil at most three singleton leaves. Consequently $V_B\ge4+3-3=4$. This rules out $D=2$ below thirteen names.

## Two-table constructions

Use $J$ as the primary bits, and two more bits $a,b$ as the low and high bits of a label. Pair primary vertices along coordinate zero, one even and one odd in each edge. At some vertices designate an extra. In setting $B$ every vertex of parity $p$ has label $p$, and a vertex with an extra also has label $3-p$. Setting $A$ is obtained by moving the label-zero names to the opposite endpoint of their edge, preserving every other reading. Thus only primary coordinate zero changes by name. All count projections omitting any primary bit agree, since the moving names have a single parity and common label. We will make one small deletion for the odd case.

On $B$ a vertex without an extra is a winner. With the label convention just given, **the optimal count on $B$ equals the number of vertices without extras**, in any arrangement. Use a virtual row at each such vertex of parity $p$, giving it label $3-p$. Every successful leaf of a padded tree agrees with some virtual row.

* On all primary bits this follows from the winner definition. If just $a$ is bought among the labels, the edge has a core name at each reading. A singleton requires the absence of an extra at the opposite endpoint, whose virtual row gives that same reading.
* With just $b$, a singleton requires exactly one extra on the edge and $b=1$. The other endpoint supplies the virtual row. With both labels, each parity has two core names on the square so only $b=1$ can win. A singleton has exactly one extra of the selected parity. The second vertex of that parity supplies the virtual row.

A virtual row follows only one path. This proves the upper bound, attained by purchasing $J$.

**Even $h\ge4$.** On $f$ edges give both endpoints extras. On one further edge give only the odd endpoint an extra. The remaining $(f-1)/2$ edges have none. Then $N=5f+2$ and $F=f$. On $A$ read all primary bits except coordinate zero. On a two-extra edge, complete the primary batch to win once. On the mixed edge use $a$ to win once among three names. On an empty edge use $a$ to win twice. Thus $V_A\ge2f$ and $V_B=f$. There are exactly two compatible tables on $J$. A smaller offset would drive an even count below zero, and one further offset would give $f+1$ winners.

**Three purchases.** On two edges give both endpoints extras. On one give only the even endpoint an extra. Leave one edge empty. Then $N=13,F=3$ and the same argument gives $V_A\ge5,V_B=3$. One further offset would give only two winners.

**Odd $h\ge5$.** Choose a special odd vertex $o$. Leave both endpoints of its edge and of $f/2$ other edges without extras, including all edges containing a neighbor of $o$. This is possible since $f/2\ge h-1$. Give both endpoints of the remaining $f$ edges extras. From both settings delete the same label-one core name at $o$. In $B$ this makes $o$ empty, in $A$ it retains label zero alone. Now $N=5f+1,F=f+1$. The even zero on $A$ and odd zero on $B$ exclude any more offsets. As above, one can win $f$ times on the full edges of $A$, $f$ on the empty pairs and once on the special edge. Thus $V_A\ge2f+1$.

We show $V_B=F$ despite the deletion. In the virtual-row argument before deletion there were $F+1$ potential charges, including $o$. Follow the primary decisions to the first label test, separately on each path. If the path with the primary readings of $o$ buys no label, its empty terminal point cannot win. Otherwise consider the primary subcube $P$ on which this path first buys a label. All other subcubes use the original argument. Write $M_e,M_o$ for the numbers of even and odd vertices without extras in $P$, counting $o$ in $M_o$. We show at most $M_e+M_o-1$ successes there.

* First buy $a$. The branch $a=0$ still charges at most $M_o$ successes to missing odd extras. It has no missing core since all even core names remain. For $a=1$, follow the answers of $o$, and if $b$ is requested, simulate $b=1$. If $b$ is never requested on this path, the final edge has no $a=1$ name. Its even neighbor has no extra and $o$ has no core. Thus at least one even charge is lost. If $b$ is requested, the final square contains two even neighbors without extras, losing both charges. Any new singleton with $a=1,b=0$ must have a square containing $o$, and at most one such path exists. In either case this branch earns at most $M_e-1$.
* First buy $b$. At $b=0$ any singleton must be on a path consistent with the deleted core, hence at most one. At $b=1$ only extras remain. Follow the readings of $o$, simulating $a=1$ if requested. Without $a$, the final edge has no extras and cannot earn either of its two charges. With $a$, both missing even extras of the final square are unused. Thus this branch earns at most $M_e+M_o-2$.

In these arguments the simulated path may have zero actual mass. Complete the policy arbitrarily there so that every leaf is a depth-$h$ path. Each missing charge refers to its virtual row on that very path. This proves the upper bound for odd orders.

## Three-table upper bound

Suppose at least three count tables on $J$ agree with the data, so $F\le f$ by disjointness. If the extreme offsets differ by at least three then $N\ge3H/2+2F$ as in the parity argument above. Since $f\ge H/4$,
$$
 \frac{D}{N}\le\frac{F}{3H/2+2F}\le\frac{f}{3H/2+2f}
 \le\frac{f}{3H-4f}.
$$
If they differ by two, write $c(x)$ for the minimum of the three counts at primary word $x$. The counts are $c(x),c(x)+1,c(x)+2$ in one order or the other. The middle winners are exactly the $F$ zeros of $c$. The extreme winners together are exactly the $2F$ ones. Hence
$$
 N=H+\sum_x c(x)\ge H+2F+2(H-3F)=3H-4F.
$$
Use $D\le F$ again. Both upper bounds require only the total number of winners.

## Three-table construction

At every primary vertex of parity $p$ assign labels 0 and 1 to the following parity halves. For $d=0,1,2$ place the first $d$ labels on even vertices and the remaining labels on odd vertices. Additionally, give a vertex with $c=1$ label $2+p$, a vertex with $c=2$ both labels 2 and 3, and a vertex with $c=0$ neither. The extra assignments never change. As above the two moving labels can be aligned on everything except coordinate zero, and every projection missing any primary bit agrees. For the middle setting the core label is $p$.

Use $f$ vertices with $c=0$, $f$ of each parity with $c=1$ and the remaining $H-3f$ vertices with $c=2$. This gives $F=f$ and $N=3H-4f$. The middle value is $f$. Place a virtual row at each zero vertex, with label $2+p$. Every singleton leaf in the middle setting is compatible with a virtual row. On primary-only leaves this holds by definition. At a leaf with only $a$ among the labels, a singleton requires the matching parity vertex of the edge to have no extra. With $b$ alone it requires a single extra in the edge, so the opposite endpoint is a zero. With both labels, a singleton can occur only on $b=1$. A square has two vertices of the selected parity, so at least one must have no extra. This proves the claim. The two extreme scalar values cannot exceed $2f$ since any fixed tree uses at most $f$ successes from $J$ and otherwise has the same leaf counts as in the middle setting.

For **odd** $h$, pair the vertices along coordinate zero with $f$ edges of two ones, $f/2$ edges of two zeros and one edge of two twos, referring to $c$. Start with every primary test except coordinate zero. At either extreme, take that coordinate on one-edges for $f$ wins and take $a$ on zero-edges for $f$ further wins. This attains the bound. There are only two different values in this construction.

For **even** $h$, take $f-1$ edges of two ones, $(f-1)/2$ edges of two zeros, and the two remaining edges with even, odd pairs $(2,1)$ and $(1,0)$. At $d=2$ the odd ones win on $J$. Use the last primary bit on the one-edges and on $(2,1)$. Use $a$ on the zero-edges and on $(1,0)$, winning twice on each zero-edge and once on the last. This gives $2f$ wins. At $d=0$ the even ones win on $J$, and keeping them all while winning twice on each zero-edge gives $2f-1$.

### Why the three even-budget values really differ

Suppose $d=0$ also permitted $2f$ wins. This requires all $f$ even winners by primary-only paths. The other $f$ wins must use labels and consume every virtual row at a zero vertex, since their leaf counts agree with the middle setting. Partition the primary cube at the first label purchase, retaining as singleton parts any paths buying only primaries. Each part buying a label is a subcube $P$ of dimension $k\ge1$ without an even one, since any such vertex must win using only primary tests.

In total there is one more odd zero than even zeros. Some part buying a label must have more odd zeros than even zeros. There is just one even two on the whole cube. Consequently this part contains that two and all its other vertices are zeros. It has $2^k-1$ virtual rows. We show the first label purchase cannot collect them all. Use the middle counts for the calculation.

* Starting with $b$ retains all core names at $b=0$. No leaf there can isolate one as an edge has two core names and a square has two at each parity. The two extra names at $b=1$ contribute at most two, and none when $k=1$.
* Starting with $a$ divides the cube into two branches each with $2^{k-1}$ remaining leaf slots. If a branch never buys $b$, its edge containing the exceptional vertex has at least two names at this $a$. If it ever buys $b$, the child $b=0$ can never isolate a core name on the resulting square. Either way at least one slot per branch fails.

Thus at most $2^k-2$ successes are possible. This contradicts full use of the virtual rows and proves the three values are $2f-1,f,2f$.

## Limits and checks

Only the labeled counts specified at the start and the total on the missing batch are required to agree. Neither identical named diagnoses nor identical profiles of cell sizes are assumed. The finite maxima above are for reporting winner totals ($r=0$). At any fixed $r$, replace each primary bit in the even-budget examples by the parity of $r+1$ shares, including every extension. No set of $r$ readings recovers even one primary bit. All winner projections through $r$ therefore agree. The [tape argument](SCALAR.md) preserves all probabilities and the alignment by one changed test. Only two or three offsets remain possible because the cell counts on the expanded primary cube are identical copies by parity. Taking larger original budgets proves the supremum claim for each fixed $r$. This does not establish the same limit when $r$ grows with the budget.

The [four-table bound](NARROW.md) uses $4F\le H$ and a spread of at least three. It is sharp even when all four values differ at $h\ge4$ and width at least $h+3$. For five or more count tables the singleton pattern must vanish by the [offset bound](THRESHOLD.md), so the range is zero.

Run the [standard-library checker](scalar_range.py) in this directory with Python 3.11 or later.

~~~sh
python -BS scalar_range.py --check
~~~

It compares all required projections and forced first-test values with the [retained calculation](scalar_range.json) on the two- and three-table examples at budgets 3 through 9 and the one-reading parity lifts at budget 8. To compute the values, for each $h$-batch keep its singleton cells. At every smaller batch and its observed answers, take the maximum over unused tests of the sum of the scores at the two extended cells. Empty cells have score zero. This evaluates trees of full depth. Padding any shorter successful path preserves its success. This is a finite check of the constructions. The inequalities and limiting statements use the arguments above.

## Why the placement matters

The odd-budget construction protects the neighbors of its exceptional missing word. [The controls](range_controls.py) independently check the small-cube argument and try all 3,003 placements of the extra-free edges at budget five. With the deleted vertex fixed to one, the eleven protected arrangements give counts 21 and 11. The other 2,992 give 22 and 13. This finite negative control illustrates the need to specify which arrangement the proof uses.

~~~sh
python -BS -m tools.batchcheck.range_controls --check
~~~

[Detailed results](range_controls.json) · [Number of distinct values](NARROW.md) · [Two spare tests](SCALAR.md)
