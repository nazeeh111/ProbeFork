# Fixed extra width reduces the remaining adaptive boundary question to finite data

This is a **necessary condition** on asymptotically sharp families. It
does not assert that all convex combinations in the condition are
realizable under named agreement. The argument applies to any adaptive
prefix. Fix integers $r\ge3$ and $W\ge3$. Let the width be $m=k+r$
and bound class sizes by $W$ in both settings. Assume only one changed
detector $e$ and
matching fixed-batch named certifications, in addition to order-$k$
agreement. No matching of profiles above order $k$ is needed.

For any sequence approaching the weighted boundary, every limit pair
$(x,y)$ belongs to a finite union of line segments. Each segment is
the convex hull of exact boundary scores of internal problems having

* the same order $h\ge1$, width $h+r$, and cap $W$,
* one changed detector and matching fixed-batch named certifications,
* a common signed histogram $D_*$ of complete words on A minus B,
* $h+r\le1+(r-1)2^rW^2$.

The tests and detector can be relabeled consistently before comparing
the internal problems. The segment may degenerate to a point. This
gives a bounded residual test for excluding proposed boundary points
at fixed $W,r$. The bound can be large. A mixture of the two pure
endpoint problems is ruled out separately by [NAMED.md](NAMED.md).
The result here does not preclude overlapping segments from different
signed histograms.

## Low degree and the number of relevant bits

For a given problem set $D(w)=A(w)-B(w)$, where $A(w),B(w)$ are
complete-word multiplicities. Put
$$
 P(w)=(-1)^{|w|}D(w).
$$
All Fourier coefficients of $D$ at degree at most $k$ vanish.
Multiplication by parity complements the Fourier index. Hence $P$
has degree at most $r-1$ and is integer valued with $|P|\le W$.

Call a coordinate relevant if toggling it can change $P$.
For any relevant coordinate $j$ the finite difference between its
two restrictions is a nonzero polynomial of degree at most $r-2$.
It is nonzero on at least $2^{-(r-2)}$ of the assignments, by fixing
variables outside a highest-degree monomial. On that fraction its
square is at least one. With uniform input and $w^{(j)}$ the word
obtained by flipping $j$, orthogonality gives
$$
 \sum_j \mathbb E [P(w)-P(w^{(j)})]^2
 =4\sum_T |T|\widehat P(T)^2\le4(r-1)W^2.
$$
Thus at most $(r-1)2^rW^2$ bits are relevant. Let $F$ consist of all
irrelevant **ordinary** coordinates, excluding $e$. Any batch omitting
one of them has equal labeled projections, even above order $k$, by
pairwise cancellation of $D$.

## Every good prefix buys all of $F$

Use a count-optimal prefix tree and denote its total weighted slack
by $G=WN+WR+3M-(W+3)C$. As in [PREFIX.md](PREFIX.md), the total
per-arm mass $B$ of cells outside $X$ and $Y$ is at most
$(\max(2W,W+3)+1)G$. This remains true for adaptive prefixes since
the argument is cellwise. In a sequence tending to the boundary,
$G=o(N)$ and $B=o(N)$.

Each good leaf has at least two distinct last actions with discrepant
forecasts. In $X$ each arm has a splitter which is constant on the
other arm. In $Y$ the two isolators have absolute count discrepancies
$1$ or $W-2$, nonzero for $W\ge3$. Each of the two discrepant
extensions must include all of $F$. Their intersection is the prefix,
so the prefix already contains $F$. It also contains $e$ by named
agreement. As soon as a good leaf exists, $h=k-|F|\ge1$.

## Accounting after prepayment

Condition on each assignment $a$ to $F$, removing those columns.
Both settings retain the same names in this conditioned problem,
because only $e$ changes. The residual order is at least $h$, the
width is $h+r$, and the named condition is inherited by adjoining
$F$ to every fixed batch. The signed histogram is
$(-1)^{|a|}D_*$ for one common $D_*$, so interchange the settings
if necessary. This preserves all pooled scores.

Write $N_a,R_a,M_a,C_a,G_a$ for the residual values at budget $h+1$.
Buying the columns $F$ first gives $R\ge\sum R_a$,
$M\ge\sum M_a$ and $C\ge\sum C_a$. We also have
$C\le\sum C_a+2B$. Given the conditioned assignment, simulate the
original count prefix. Supply readings in $F$ as requested and buy at
most $h$ other tests. Before the original final decision the displayed
information is reconstructible from the raw transcript. A good path
uses exactly $h$ purchases outside $F$ in its prefix, and its remaining
version spaces and final displays coincide with the conditioned ones.
Thus the simulation can reproduce every good success. A path that
would require another purchase outside $F$ in its prefix
may be abandoned. This costs at most $2B$ successes pooled.

Consequently
$$
 \sum_a G_a + W(R-\sum R_a)+3(M-\sum M_a)
 = G+(W+3)(C-\sum C_a)
 \le G+2(W+3)B=o(N).
$$
All terms on the left are nonnegative. Each positive residual slack
is an integer of at least one, and each $N_a$ is at most
$W2^{1+(r-1)2^rW^2}$. The residuals with any positive slack therefore
carry only $o(N)$ names. The original scores divided by $2N$ differ
by $o(1)$ from the weighted averages of the zero-slack residual scores,
weighted by $N_a$. There are finitely many internal problems at the
bounded width and class cap up to relabeling of names, so along a
subsequence the common signed histogram and width can be fixed. This
proves the necessary condition.

At $W=2$ the forecast argument can fail when both $Y$ isolators have
zero discrepancy, so the statement above deliberately excludes it.
