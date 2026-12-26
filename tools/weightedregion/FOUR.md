# Four batches suffice for all named discrepancies in the sharp construction

A variant of [REGION.md](REGION.md) reduces five exceptional batches
to four while preserving the other conclusions at width $k+3$.
This is a sufficient construction. No minimality claim is made.

Keep the payload table, marker assignments and notation. For odd $t$
choose integers $3\le b<d\le(t-1)/2$. Use $Y$ on the **outer** folded
layers $\min(|a|,t-|a|)<b$, $X$ on the next layers through $d-1$, and
$Z$ in the center. The low-weight $Y$ side is $Y_0$ and the high-weight
side $Y_1$.

Place one additional 101 site for both detector answers at each of
two ordinary contexts, $a=0$ and $a=u=(0,1,\ldots,1)$. Between
settings flip $e$ on these four names, as on the markers. Their
histogram is unchanged. The complete partition of names and the
labeled agreements follow as before.

The proof of all fixed profiles extends to the new guards. At batches
including all contexts, pair the two guarded ordinary contexts of
opposite $Y$ polarity with each other, matching opposite $p$ by a
suitable choice of $e$. Pair all remaining low and high $Y$ contexts
arbitrarily in the same way. For $X,Z$ just flip $e$.

To verify signed inequivalence let $N$ include all four guards.
The numbers of ones in $i,j,s$ are $(N-4-X)/2+4,(N-4-X)/2,Y+4$.
They are strictly decreasing and below $N/2-2$, since $X>8$.
The first ordinary bit has $N/2-2$ ones, and every other context
position has $N/2$. Thus $i,j,s$ are fixed with no complements.
The payload 101 occurs precisely at the guards. Its four context
words form two disjoint edges in the detector direction, at mutual
ordinary distance $t-1>1$. Hence the detector direction is fixed.
A signed mapping of the ordinary coordinates must preserve the
set $\{0,u\}$. If it takes 0 to $u$, it permutes coordinates and
then flips the coordinates in the support of $u$. A word of ordinary
weight $b-1$ can be chosen so that its permuted support lies inside
that of $u$. Its image has weight $t-b$, mapping a $Y$ context to
an $X$ context, impossible since only $Y$ has heavy classes.
Thus only ordinary permutations preserving $u$ are possible, and
these are symmetries of both tables. Complementing $e$ fails on
the heavy words and leaving it unchanged fails on the markers.

Ordinary context coordinates except the first are exchangeable.
Prepay $t-3$ of them, leaving three ordinary context bits and the
detector. The same common-prefix reasoning applies. A prepaid word
of weight $q$ sees remaining ordinary weights $q$ through $q+3$.
At most
$$
 2+12\binom{t-3}{\lfloor(t-3)/2\rfloor}
$$
prefixes encounter a guard or a mode transition. Each residual part
has at most $16(W+3)+4$ names per arm. The normalized error still
vanishes. Reorder the folded quantiles as $Y,X,Z$ with three outer
layers reserved for $Y$, at vanishing cost. This proves the same
closure.

The complete list of fixed batches changing any named status is now

| Batch | Disagreeing names |
| --- | ---: |
| $c,i$ or $c,j$ | $(Y-2)W+X$ |
| $c,i,s$ or $c,j,s$ | $(W+1)Y+X+4$ |

Indeed on incomplete contexts the earlier argument for markers still
works. Whenever a guard name changes its observed detector reading
and an ordinary coordinate is missing, its own ordinary context and
a neighbor in that missing direction have the same $Y$ polarity,
since $b\ge3$. They give opposite $p$ at either $e$. Together their
common sites contain 000,001,110,111. Any batch not observing both
leading bits therefore leaves a competitor for the guard. On both
leading bits the guard can collide only with a marker, and both
change detector polarity together.

With all contexts purchased, on either single leading bit without
$s$ each guard blocks one heavy disagreement per guarded ordinary
context. With $s$ also purchased the unchanged heavy and light
differences are unaffected because the guard has $s=1$. The guard
itself alternates between being alone and colliding with the shared
light at $s=1$ as $p$ changes. This adds four disagreements. On
both leading bits the guards and markers move together, so their
certification statuses agree. The other batches agree as in the
earlier construction.

Run `python3 -BS -m tools.weightedregion --only four` to verify the
per-batch profiles and exact mismatch counts at $t=9,W=3$ on 2,284
names per setting. The checker verifies the simultaneous permutation
symmetries of the paired names before reducing the 8,192 batches by
those symmetries. See [four.json](receipts/four.json).
