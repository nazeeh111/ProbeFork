# A quantitative obstruction to mixing the two named endpoints

This is a restriction on one interpolation method. It does not determine
the entire joint region under fixed-batch named agreement. The
construction in [REGION.md](REGION.md) changes the names certified on
some fixed batches.

Let two internal problems $P,Q$ have the same matching order $h\ge1$
and test labels, with budget $h+1$ and $K=2^h$. Both match labeled counts
through $h$. Each arm in each problem has class size at most a fixed integer $W\ge2$.
Write $N_P,N_Q$ for the respective numbers of names per arm. Let $D_P,D_Q$
denote the signed complete-word histograms A minus B, counting names.
On $Q$ only, require one changed detector $e$ by name and the same
names certified in both settings for every fixed batch. No fixed-profile
assumption or restriction on signed equivalence is needed. Both
problems may optimize over arbitrary adaptive policies.

## Quantitative bound

If $D_P=D_Q$, the mask and counts endpoint deficits
$$
 d_P=1-2x_P,\qquad d_Q=W-2(W+3)y_Q
$$
satisfy
$$
 [1+10W(2W+1)]d_P + 40W(W+3)(3W+13)d_Q\ \ge\ 1 .
$$
In particular one cannot have $x_P\to1/2$ and
$y_Q\to W/[2(W+3)]$ in this design, even with growing internal
order and arbitrarily many payload columns. The displayed constants
are convenient upper estimates. The argument also gives a short
exact endpoint contradiction.

## Cells of the two kinds

If at most $h$ tests exist, the mask gain is zero and the claim holds.
Otherwise take the first $h$ tests of a count-optimal tree in each problem,
padding early stops. All signals before those tests have been bought
are computable from the raw history. Each occupied cell has the same
number $n$ of names in each setting by labeled agreement. Use $r,m,c$
for the local raw, mask and count optima with one final purchase.
Then $C=\sum c$, $R\ge\sum r$, and $M\ge\sum m$.
The [one-cell argument](../../paper/masks.tex) gives
$$
 c-r\le \min(n,2W),\qquad
 c-m\le W,\qquad Wn-(W+3)(c-m)\ge0.
$$

In $P$ put $F_P=N_Pd_P=N_P-(M_P-R_P)$. Since
$F_P\ge N_P-(C_P-R_P)\ge\sum(n-c+r)$, all occupied cells except
a set of total per-arm mass
$$
 B_P\le(2W+1)F_P
$$
have $c-r=n$. Indeed a positive integer slack $f=n-c+r$ implies
$n\le f+2W\le(2W+1)f$. When $c-r=n$ both separate last actions must
resolve every name, and a common last action earns exactly $n$. There
must be two classes in each arm with disjoint sets of splitters. A
single class on either side would permit resolving both arms completely.
Thus the total number of classes across both arms is at most
$4K+2B_P$.

In $Q$ put $F_Q=N_Qd_Q=WN_Q-(W+3)(C_Q-M_Q)$. Then
$$
 F_Q=\sum f+(W+3)(M_Q-\sum m),\qquad
 f=Wn-(W+3)(c-m).
$$
Call an occupied cell good if $f=0$. The total per-arm mass $B_Q$ of
the other cells satisfies $B_Q\le(W+4)F_Q$ since
$n\le W+3+f/W$ when $f>0$. On a good cell the one-cell bound forces
$n=W+3$ and $c-m=W$. Indeed a positive gain $v$ requires
$n\ge v+3$ and $v\le W$, with equality in the ratio only at $v=W$.
The masks coincide, $r=m=W$, $c=2W$, and **each** arm has four
classes of weights $W,1,1,1$. To see this, copy the optimal splitter
of the opposite arm. Its loss must equal $W$ on this arm, impossible
with at most three classes. With at least four, the optimum isolates
one class of size $W$ and the three others must be units. The opposite
arm's optimal splitter isolates nothing on this arm, hence partitions
the four classes two and two.

We may assume $d_Q<1/[2(W+4)]$, since otherwise the claim already holds.
Then $B_Q<N_Q/2$ and there is a good cell. Every good cell has a path
of $h$ tests $S$ with an extension by one test showing a count discrepancy.
All $2^h$ assignments on that fixed $S$ have mass at least one. In fact
the difference table on the extension sums to zero along every bit by
order-$h$ agreement, so it is a nonzero constant times parity.
Consequently $N_P\ge K$ too, since $D_P=D_Q$.

The number $g$ of good leaves in $Q$ is at least $K-B_Q$, including
the possibility of empty slots elsewhere in the tree. Consider the
maximal subtrees with no good descendant. Each has a good leaf in
its sibling subtree. For a root at depth $j$, that good leaf's
queried set $S$ contains all $j$ tests down to this root, since
the split at the parent uses the same test on both children.
At least $2^{h-j}$ names on each arm therefore reach the root,
one per completion on $S$. This many slots are lost there. Sum over
the disjoint maximal subtrees. We also have
$N_Q\le (W+3)K+B_Q\le2(W+3)N_P$.

## Moving the changed detector to the end

Every good path in $Q$ includes $e$. Otherwise the surviving names
are identical in both settings, and the fixed-batch named condition
makes the last-action rewards identical for every action, including
the choice $e$.

At a good leaf choose $i$ isolating the heavy class of A and $j$
isolating the heavy class of B. Orient both locally so the isolating
answer is 1. Call the leaf exceptional if both heavy words give 11 on
$ij$. Let $g_a,z_a$ count good and exceptional good leaves with $e=a$
for $a=0,1$. We prove
$$
 R_Q\ge 2Wg_a+2z_a\qquad(a=0,1).
$$
Run the raw simulation of the prefix, pretending that $e=a$ whenever
it is requested. Use only $h-1$ actual ordinary purchases. Any branch
that could reach a good leaf with this assumed answer is now determined.
If necessary, simulate the assumed detector answer after the last
ordinary purchase. Paths still requiring an ordinary bit at that point
have no such good leaf. Each retained path fixes a batch $T$ of $h-1$
ordinary tests and their answers. The corresponding ordinary cells
are disjoint within this simulation, even when the original policy
was adaptive.

In the original cell $T,e=a$, test $i$ resolves the heavy A class
and no B class. By fixed named certifications on $T,e,i$, every
one of those $W$ names must be certified on B as well. They retain
all their ordinary readings, so they must cross to $e=1-a$ and
be a single certified class there at $i=1$. The cap ensures that
class has exactly $W$ names. Thus buying $e$ and $i$ gives at least
$2W$ pooled successes for this ordinary cell. The symmetric claim
holds for $j$ and the heavy B class.

At an exceptional leaf, on $T,e=a$ the counts of $i=1$ are $W,W+1$
on A and B respectively. Those of $j=1$ are $W+1,W$. At $T,e=1-a$
the two differences reverse by the order-$h$ match on $T,i$ and $T,j$.
The crossed heavy classes just identified have $ij=11$. Thus the
counts of $i=1$ at $1-a$ are $W+1,W$, and of $j=1$ are $W,W+1$.
The reading 01 has exactly one name on A at $a$ and exactly one on
B at $1-a$, and none on the opposite arm at each of those detector
answers. Buy $i$, then $e$ if positive or $j$ if negative. This
earns $2W+2$. The two ordinary simulations prove the displayed bound.

Averaging gives $R_Q\ge Wg+z$ for $z=z_0+z_1$. Since
$M_Q\le Wg+2B_Q+F_Q/(W+3)$, at most $(2W+9)F_Q$ good leaves
are exceptional. There are therefore at least
$$
 L\ge K-(3W+13)F_Q
$$
nonexceptional good leaves. The estimate for $L$ uses only the assumptions on $Q$.

## Counting signed sites

Restrict $D_Q$ to a nonexceptional good cell. Suppose just one heavy
word has $ij=11$. After exchanging arms and coordinates if necessary,
A has heavy 10, two light classes at 01 and one at 00. B has heavy 11,
one light at 10 and two at 00. The heavy 10 contributes positive
mass even if an opposing unit sits at its site, since $W>1$.
Both light 01 sites are positive. Heavy 11 and at least one 00 site
are negative. Thus at least five distinct signed sites occur.

Otherwise the two heavies are 10 and 01. A has two light classes at 01
and B has two at 10. Each heavy outweighs any single opposing unit and
at least one of the opposing sites differs from the heavy site.
There are at least four signed sites. If there are exactly four, $i$
splits both the two positive and the two negative sites.

Apply the prefix tree of $Q$ to $P$, using its raw history simulation.
On each of the $L$ selected leaves at least four classes across the
two arms of $P$ are required, since the complete signed histograms
are identical. If exactly four occur, they must occupy the four
signed sites with the indicated signs. Buying $i$ resolves all names
in both arms of $P$ on that leaf. There are at most
$E=4(K-L)+2B_P$ classes beyond the required four per selected leaf.
A selected leaf with $u\ge5$ classes has $u\le5(u-4)$, and all
unselected classes are already excess. Hence at most $5E$ classes
can be missed globally. Every missed class costs at most $W$ names.
We obtain
$$
 2N_P-5WE\le R_P\le N_P+F_P .
$$
At the exact endpoints $B_P=0$ and $L=K$, immediately contradicting
$R_P=N_P$. In general substituting the bounds yields
$$
 N_P\le [1+10W(2W+1)]F_P+20W(3W+13)F_Q.
$$
Divide by $N_P$ and use $N_Q\le2(W+3)N_P$ to finish.

## Consequence for threshold interpolation

Suppose $t$ added selector bits choose between two fixed internal
pairs, using $P$ for weight at most $b$ and $Q$ otherwise, $0\le b<t$.
Interchange the arms at odd selector parity. Agreement through order
$k=t+h$ implies agreement within each internal pair through $h$ by
conditioning on all selectors. For any payload batch of size
$h<r\le k$, observe it and fix $t-u$ selectors, with $u=r-h$.
Choose the fixed weight $v$ so that $0\le b-v<u$.
The difference projected onto the batch is, up to sign, the projection
of $D_P-D_Q$ multiplied by
$$
 \sum_{j=0}^{b-v}(-1)^j\binom uj
 =(-1)^{b-v}\binom{u-1}{b-v}\ne0.
$$
Thus $D_P-D_Q$ has every projection through order $k$ zero. If
nonzero it must have at least $2^{k+1}$ support sites. Indeed any
smallest nonzero projection is a nonzero parity table.

In particular when $2(N_P+N_Q)<2^{k+1}$ the full signed histograms
must agree. For putative near endpoints, eventually $d_P<1/2$,
$d_Q<1/[2(W+4)]$. Then $N_P\le4WK$ by $C_P-R_P\le2WK$, and
$N_Q\le2(W+3)K$ as above. The support condition holds once
$2^t>6(W+1)$. Thus growing selector order cannot combine asymptotically
pure endpoints of this kind, even when the payload is also growing
and the selectors are fewer than the payload columns. The named
condition here concerns the internal $Q$ and its changed detector,
as is automatic when the common changed detector lies inside the
payload and selector readings are unchanged by name.

## Finite checks

Run `python3 -BS -m tools.weightedregion --only named` to enumerate
all possible coincidences of signed sites at the projected $ij$ readings
for three class caps. The checker also exercises the extra raw gain in
exceptional cells, a counterexample when named certification is dropped,
and the alternating binomial identity. See the [receipt](receipts/named.json).
