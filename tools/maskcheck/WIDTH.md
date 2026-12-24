# Repeated responses and the number of tests

This note gives the arguments behind [aliases.py](aliases.py). In the
[experiment](README.md) the pooled count gain of interest is $C-M$, out
of $2N$ equally weighted setting and name pairs. Write $y=(C-M)/(2N)$.
Let $W$ be an integer cap on class size in at least one setting. The
deadline is $k+1$ and the labels of all batches of size at most $k$ have
the same distribution on both sides.

| Number of tests | Largest possible $y$ |
| --- | ---: |
| Through $k+1$ | $0$ |
| $k+2$ | $(W-1)/(2(W+2))$ |
| At least $k+3$ | $W/(2(W+3))$ |

These optima allow a global test polarity flip. With that and all other
signed permutations of the response **multisets** ruled out, the final
value remains a supremum over growing orders at width $k+3$ for $W\ge2$.
For distinct complete words the [three-range construction](README.md)
uses width $k+4$.

## Upper bound

Fix any count-optimal prefix of $k$ purchases, padding early stops if
needed. All its observations can be simulated from raw readings. Each
occupied leaf contains $n$ names on each side. A difference in masks
already discloses the setting. With equal masks, copy the unrestricted
side's best splitter and bound the loss $d$ on the capped side. If no
test splits, the entire remaining class is already identified.

Two classes are both resolved by every splitter. With three, every
splitter resolves at least one name, and the largest possible success
count of a split is $\min(W,n-2)$. Thus $d\le W-1$ and $n\ge d+3$.
With four or more classes, at most one can be isolated and it has size
at most $\min(W,n-3)$. Two remaining binary positions allow at most
four classes. If all four occur they fill the square and no single
split can isolate a class.

The gain from counts over a common splitter cannot exceed $d$. For a
positive gain the ratio $d/n$ is bounded by $d/(d+3)$, increasing in
$d$. Summing across the prefix and dividing by $2N$ gives the display.
Buying every test suffices when they all fit. Extra constant tests can
be added to an attaining example without increasing the gain bound.

## Three cores

For a context $a$ of $k-1$ bits and an index $p$, set
$e_A=p\oplus\operatorname{parity}(a)$ and $e_B=1-e_A$.
The ordinary readings are the context and a short payload. Set
$L=2^{k-1}$. Each row of the table lists payloads in order, with
multiplicities $W,1,\ldots,1$. The names in each complete class are
identical across settings. Only $e$ changes.

| Family | $p=0$ | $p=1$ | $N$ | $R=M$ | $C$ |
| --- | --- | --- | ---: | ---: | ---: |
| Narrow | 10, 01, 00 | 01, 10, 00 | $2L(W+2)$ | $2L(W+1)$ | $4WL$ |
| Alias | 100, 010, 011, 001 | 110, 101, 000, 001 | $2L(W+3)$ | $2WL$ | $4WL$ |
| Compact | 100, 010, 011, 001 | 110, 100, 001, 000 | $2L(W+3)$ | $2WL$ | $4WL$ |

Any discrepancy through order $k+1$ requires the entire context, $e$,
and one payload test. Omitting a context bit cancels differences by
parity. Omitting every payload balances the two values of $p$, even
stratifying by full class size. On each possibly discrepant projection
all outcomes occur, since each payload coordinate takes both values at
each $p$. In particular no informative mask can differ at a live
decision. Complementing $e$ preserves every fixed batch profile and
every named diagnosis.

### A reduction to two choices

Call the context bits and $e$ the $k$ shares. At fixed setting, $p$ and
payload, the first $k-1$ answers to distinct share requests are uniform
independent bits. The last is fixed by parity. A success needs at least
$k-1$ shares. Two unmeasured shares could be flipped together to preserve
$p$ and every purchased reading while changing the context.

Supply a tape of $k-1$ share answers to the policy in order of request.
Pad paths as necessary to assign every name its tape. The tape and
the setting, $p$ and payload reconstruct the context uniquely after
completion by parity. Each tape carries the full collection of payload
cases. Paths attempting a third purchase beyond the prepaid shares
cannot succeed. We can therefore bound success by giving the tape
up front and allowing two choices, one of which can be the last
share at either step. Buying all context bits first implements this
reduction. For an upper bound on counts we may also disclose the setting.

On the narrow core, opening either payload coordinate gives $W+1$
successes per setting on its positive branch by buying the last share.
The negative branch contains two ordinary payloads at each $p$, both
shared. With the last share first, a common payload choice isolates a
class of size $W$ on one side and one on the other. The two branches
together again give $W+1$ per setting on average. Counts disclose the
choice of the heavy class for $W>1$. At $W=1$ either choice is optimal.

In the three-bit cores the best successes on a tape per setting following
a first payload test $i,j,s$ are $W,W,1$. In each case only the positive
branch can certify a class. This can be checked by splitting the displayed
payloads on each of the other coordinates and separately on $p$. For
example $j=1$ followed by $i=1$ isolates the heavy 110 class. After
buying the last share first, $i$ isolates the heavy class for $p=0$,
and $j$ does so for $p=1$. No test can certify a class on both sides of
the same last-share answer. Counts distinguish the two sides by $W$
versus $W+1$ names with $i=1$. This proves the core totals.

### Minimum purchases on the alias core

For the alias row, the minimum raw cost is $2L((k+2)W+8)$. On every tape
the best score requires two residual decisions on every successful path.
At least one residual decision must occur for every case on that tape.
The cheapest productive first branch is $j=1$, containing $W+2$ names
per setting. The alternatives are $i=1$ with $2W+1$ and, only at $W=1$,
$s=1$ with four. Opening the last share requires continuing on both
branches. Thus each tape requires at least $2(3W+8)$ residual purchases
plus the $k-1$ share costs of every success. Reading $j$, then $i$ only
when $j=1$, then the context only when both are one achieves the bound.
For counts or known access both branches after a last-share opening must
continue to earn $4W$ per tape. Obtaining that last share requires all
the earlier ones, so the minimum total is $2N(k+1)$.

## Removing signed equivalence

Two extensions add eight names each. An unchanged pair at a site means
one class at each reading of $e$ with readings preserved across settings.
A weighted pair may contain more than two names. In both extensions all
unchanged additions are identical between contexts zero and one, and are
balanced at context two. The count discrepancies and mask argument for
the core still apply. At a discrepant batch, all context bits are fixed.
The core contributions at zero and one exchange because their parities
differ. Elsewhere complementing $e$ within the cells preserves their
profiles.

For a named diagnosis, a cell of ordinary readings containing both changed
and unchanged sites must contain a complete pair of each type. In that
case either value of $e$ still leaves two distinct complete words. On a
cell of a single type, adding $e$ preserves or complements the split.
The following two constructions meet this sufficient condition.

### Alias with two flags

For $k\ge4$ set flags $v,w$ to zero on the core. At contexts 0, 1 and 2
add an unchanged unit-weight pair at $ijs=001,vw=10$, and at 0 and 1
also add one name with $ijs=001,vw=11,e=0$. Any mixed ordinary cell
contains, at the unchanged endpoint's context, the changed pair at
$001,00$ and the unchanged one at $001,10$.

The vector of strict column majorities has only $s$ positive if $W=1$,
is zero at $W=2$, and has only $i$ positive for larger $W$. The
distribution of Hamming distances from this vector is invariant under
a permutation or complementation of columns. If $P_p(z)$ enumerates
payload distances counted with multiplicity, the difference of the two
full polynomials is $(1-z)^k(P_0-P_1)$ by parity. The differences in
increasing coefficient order are $(0,-1,2,-1)$ at $W=1$,
$(-1,3,-2,0)$ at $W=2$ and $(W,-W-2,1,1)$ otherwise. None vanishes.

The exact scores are

$$
R=M=2WL+16-2\,\mathbf{1}_{k=4},\qquad C=\mathrm{Known}=4WL.
$$

Restricting a raw tree to the core caps its core successes at $2WL$.
For $k\ge5$ keep the core strategy on $j=1$. On $j=0$ buy $v$. If it is
one, buy the two low context bits $a_0,a_1$, then $e,w$, resolving every
guard. At order four buy $a_0$ after $j=0$. At $a_0=1$ buy $v,e,w$.
Otherwise buy $e,a_1$ and finish with $w$ if both are zero and $v$
otherwise. Only the guard at context zero with $w=e=0$ fails. At $W=1$
the direct raw optimum is 30. Each increment in $W$ can add at most
16 successes to a fixed tree by the core bound on the number of
successful heavy classes.

Counts still resolve every heavy class because guards have $i=j=0$.
At $W=1$ the separate known optima at $k=4,5,6,7$ are $16,32,64,128$
per arm. The search first verifies exchangeability of all context bits
above the first two. It optimizes without fixing their purchase order
relative to the other tests. For $k>7$, [prepay](README.md) $k-7$ high
bits, leaving eight permanent positions and four free high bits. Only
the zero prefix retains the guards. All other parts are unguarded with
constant flags and a known parity adjustment. All parts contribute 128
per arm. Raising $W$ multiplies every class weight by at most $W$, so
the stated count follows.

### Compact with no extra tests

Use $W\ge2$ and $k\ge3$. At the vacant site $ijs=101$ insert an unchanged
pair of class sizes $(2,1)$ for $e=(0,1)$ at contexts 0 and 1. At context
2 insert one of sizes $(1,1)$. The changed sites 100 and 001 already have
both $e$ readings. Every ordinary cell meeting 101 and a changed site
contains one of these changed pairs at the guard's context.

For both settings the strict majority vector has only $i$ set. The
distance polynomial difference is

$$
(1-z)^k\left[W-1-(W+1)z+z^2+z^3\right].
$$

This excludes signed equivalence of multisets. After forgetting the
multiplicities, complementing $e$ takes one support to the other.

For $k\ge5$ the exact scores are

$$
R=M=2WL+16,\qquad C=\mathrm{Known}=(4L-6)W .
$$

Keep the core strategy on $j=1$. On $j=0$ read $i,s$. When both are one,
only guards remain, and $a_0,a_1,e$ resolve them. Restriction to the core
gives the matching raw upper bound. For counts buy all shares. The known
guard contribution to the $i=1$ count can be subtracted. The selected
payload test certifies every heavy class except $p=0$ at the three guard
contexts, where $i=1$ is contaminated.

For the matching upper bound, [direct optimization](direct.py) at
$k=5,W=2$ gives **58 per known arm**. At larger orders prepay $k-5$ high
bits, leaving six permanent positions and two free high bits. Every
nonzero prefix has the core value 64 per arm at $W=2$, and the zero
prefix has 58. Increasing $W$ multiplies every weight by at most $W/2$.
This proves the claim. At the base, counts and known access both achieve
116 pooled successes, but their minimum costs differ. Counts require
1,920 purchases and the two known arms require 954 and 950.

In particular $y$ tends to $W/(2(W+3))$ at width $k+3$. The strict gap
to the narrower-width upper bound shows why the third payload test
matters even with no signed multiset equivalence.

## The joint region with two spare positions

Here the width is $k+2$, the deadline remains $k+1$ and
$x=(M-R)/(2N)$. At fixed $W>1$ the closure over orders is exactly

$$
x,y\ge0,\qquad x+\frac{W+2}{W-1}y\le\frac12 .
$$

For the upper bound take the count-optimal prefix as above. In a cell
with different masks, the informative mask already reveals the setting,
and its gain over raw is at most $n$. With equal masks the gain from the
mask is zero. The advantage of counts is at most $(W-1)n/(W+2)$ by
the three-class argument. Sum these local inequalities. Their left sides
in counts are $(W+2)c-(W-1)r-3m$, with $r,m,c$ the three cell optima.
The global raw and mask optima can only increase on freeing the prefix.

There is also an integer refinement. Write $z=\lceil(C-M)/(W-1)\rceil$.
At least $z$ cells have positive local counts advantage, and each such
cell has $c-r\le\min(n-3,W-1)$. In every other cell $c-r\le\min(n,2W)$.
Summing gives

$$
 C-R+3z\le N, \qquad C-R+(W+1)z\le 2W\,2^k.
$$

In general width replace $W-1$ in the ceiling by $W$, and $W+1$
in the second inequality by $W$. Then each positive cell has
$c-r\le\min(n-3,W)$ by the earlier argument.

### One change with three ranges of context weights

Let $t=k-1\ge1$. Choose $-1\le b\le d\le t$. Contexts of weight at
most $b$ use A, those in $(b,d]$ use B and the rest use C below.
Write $D=W-1$. The first payload in A has multiplicity $W$, and the
other two have multiplicity one. Each payload in B and C has
multiplicity $D$. The displayed totals per context are for homogeneous
populations.

| Mode | $p=0$ | $p=1$ | $N$ | $R$ | $M$ | $C$ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | 10, 01, 00 | 01, 10, 00 | $2(W+2)$ | $2(W+1)$ | $2(W+1)$ | $4W$ |
| B | 10, 00 | 01, 00 | $4D$ | $4D$ | $8D$ | $8D$ |
| C | 10 | 01 | $2D$ | $4D$ | $4D$ | $4D$ |

In every mode the difference of the two payload histograms between
$p=0$ and $p=1$ is exactly $D(\delta_{10}-\delta_{01})$. Hence any
omitted context bit cancels the difference by parity. Omitting every
payload coordinate also makes it zero. All labeled **name counts**
through order $k$ match. Conditioning additionally on class size need
not preserve this property across modes. The single reversal of $e$
preserves all fixed profiles and named certifications. This construction
allows signed equivalence.

The known score $K$ equals $C$ on each homogeneous population. To get
the exact scores for a mixture add the following to the sums of the table
entries, using $U_j=\binom{t-1}{j}$ with zero for out-of-range indices.

| Thresholds | Correction to $(R,M,C,K)$ |
| --- | --- |
| $b<d$ | $(2U_b+4D U_d,0,0,0)$ |
| $b=d$ | $(6,2(W+1),4,8)U_b$ |

Only three tests lie outside the exchangeable set of context bits.
The [common-prefix reduction](README.md) therefore prepays $t-1$ of
them. One context bit remains. The resulting ordered pairs of modes are
AA, AB, AC, BB, BC and CC. At separate thresholds AB occurs on prefixes
of weight $b$ and BC on prefixes of weight $d$. At a shared threshold
AC occurs at that weight. All other cases are homogeneous.

[The checker](narrow.py) solves these six instances for all integer
$W\ge2$. A success total for any fixed tree is affine in $W$. Store it
as the value at two and the slope. The allowed distinctions do not
change, since the support is fixed and every nonzero count difference
is proportional to $W-1$. At each state enumerate all attainable
coefficient pairs. Both coordinate maxima must be attained by a single
pair. Checking that pair against the claimed affine expression at two
arguments therefore proves the correction. The values are retained in
[narrow.json](narrow.json).

The homogeneous gains give the three vertices. Choose context fractions
to approximate any desired name fractions as in the distinct-word
construction. The two binomial corrections divided by $N$ vanish for
fixed $W$ as the order grows. At $W=1$ all gains from counts over masks
vanish. Using only modes B and C with unit multiplicity gives the
remaining interval $0\le x\le1/2$ by the same argument.

### Census with unrestricted table structure

The second part of [narrow.py](narrow.py) enumerates every multiset of
$N=1,\ldots,8$ three-bit words and groups these by all labeled
one-test marginals. For every unordered pair in a group, including
self-pairs, it optimizes two purchases. Trying every first position
and both possible remaining choices suffices for the success count,
because padding a stop cannot lose a certified class. The cap is the
smaller of the two maximum class sizes. This census does not require
one changed test or higher-order profile or named agreement.

Both integer refinements held on all **108,981** pairs. The two
maximum class sizes differed on 57,972 pairs. Mask access improved
success on 17,628 pairs, count access over mask on 3,912, and both
improved on 720. In 432 cases the count gain was positive and the
narrow joint bound was tight. The per-size totals are in
[narrow.json](narrow.json). Run the census and six coefficient checks
together with

~~~sh
python -BS -m tools.maskcheck.narrow
~~~

## A sharp example with both gains positive at width $k+3$

The larger-width bound $x+(1+3/W)y\le1/2$ can be tight away from
both axes for **every integer $W\ge2$**. The following examples permit
the global flip of $e$. They give points on the boundary and leave open
whether the whole triangle is attainable at each fixed $W>1$.

Start at $k=2$ with one ordinary context bit $a$, three payload positions
$i,j,s$ and $e_A=a\oplus p$, $e_B=1-e_A$. A subscript indicates
multiplicity. Unmarked words have size one.

| Range | $a$ | $p=0$ | $p=1$ |
| --- | ---: | --- | --- |
| $W=2$ | 0 | $100_W,010,001,011$ | $110_W,100,001,000$ |
| $W=2$ | 1 | $000_W,001$ | $000_W,100$ |
| $W\ge3$ | 0 | $100_W,010,001,011$ | $010_W,100,001,101$ |
| $W\ge3$ | 1 | $000_W,100_{W-2}$ | $000_W,010_{W-2}$ |

For either context value the two $p$ populations have the same mass.
Their differences in one-counts at $i,j,s$ are $(-1,0,1)$ for $W=2$
and $(W-2,2-W,0)$ otherwise. Parity cancels all differences through
two measurements. The single reversal preserves all fixed profiles
and all named certifications.

[The affine search](interior.py) enumerates adaptive policies with three
purchases and gives

| Range | $N$ | $R$ | $M$ | $C$ and known |
| --- | ---: | ---: | ---: | ---: |
| $W=2$ | 16 | 10 | 16 | 20 |
| $W\ge3$ | $6W+2$ | $6W-4$ | $10W-8$ | $12W-8$ |

For $W\ge3$ every full class has positive weight throughout the
range. Each nonzero difference between conditional count messages is
constant or proportional to $W-2$. The same enumeration thus applies
to every $W$ in the range. One tree for each view attains both the
largest intercept at $W=3$ and the largest slope. As a control, setting
the 000 weights at $a=1$ to $W-2$ keeps the differences between the
two $p$ histograms unchanged. It admits four more raw successes than
the sum of the separate raw optima with the context purchased first.

At order $k\ge2$ add $k-2$ context bits and fold their parity into $e$.
The added bits and $e$ are $k-1$ shares. The first $k-2$ answers can
be supplied on a tape as above. If all prepaid shares have been read
by the last decision, any remaining disclosure is exactly the one in the
base problem after the parity adjustment. If fewer have been read, a
success still requires at least one share. All remaining shares are
exchangeable and no disclosure can improve their choice. Thus the tape
reduction multiplies every displayed count by $2^{k-2}$. The reverse
inequality follows by buying the added bits first. The checker also
recomputes twelve explicit examples at orders 2, 3 and 4.

For $W=2$ this gives $(x,y)=(3/16,1/8)$. Otherwise the gains are
$((W-1)/(3W+1),W/(2(3W+1)))$. Both lie on the claimed line.

~~~sh
python -BS -m tools.maskcheck.interior
~~~

### Why the direct two-mode interpolation fails

Consider the more restrictive design in which $t=k-1$ context bits
select between two fixed payload tables by a single nontrivial Hamming
weight threshold. The detector is the parity switch used above. There
are $h\le t$ payload coordinates. Suppose each table has equal mass
at $p=0$ and $p=1$, and let $D$ be its signed payload histogram at
$p=0$ minus the one at $p=1$.

Matching all labeled counts through $k$ forces the two signed histograms
to be identical. Buy $e$, all $h$ payload positions, and $t-h$ contexts.
Fix these contexts with $r$ ones so that the threshold $b$ satisfies
$0\le b-r<h$. Such $r$ exists for every $0\le b<t$. Summing parity
over the remaining $h$ bits gives, up to sign, the difference of the two
histograms times

$$
\sum_{j=0}^{b-r}(-1)^j\binom{h}{j}
=(-1)^{b-r}\binom{h-1}{b-r}\ne0 .
$$

Now suppose that in each homogeneous mode the relevant optimal policy
can read all shares before its last choice. To attain $x=1/2$, that
mode must have two classes at each $p$ and no coordinate splitting
both $p$ groups. Otherwise the mask cannot resolve every name with
raw control succeeding on only half.

For $y=W/(2(W+3))$, the other mode needs four classes of weights
$W,1,1,1$ at each $p$. Name the heavy payloads $H_0,H_1$. Some test
$i$ isolates $H_0$ and must split the other four classes two to two.
A constant would reveal the setting by its mask, while isolating a
class on both sides would improve raw success. A second test $j$ does
the reverse for $H_1$. Choose polarities so $i(H_0)=j(H_1)=1$.

If both heavy payloads have $ij=11$, buy the context and $i$. On
$i=1$ buy $e$ to isolate $H_0$. On $i=0$ buy $j$ to isolate the
only light class at 01. This exceeds the required raw score. If exactly
one heavy payload is 11, exchange the two group labels if needed so
$H_0$ is 10. Then the positive part of $D$ contains $H_0$ and the
two distinct light sites at 01, incompatible with two classes on that
side. Finally suppose $H_0,H_1$ are 10,01. At 10 the heavy class
outweighs any single light class and at most one of two opposing light
sites can coincide with it. The signed histogram therefore has both
signs at 10 and likewise at 01. Thus $i$ splits both groups in any
table with that same signed histogram. This again contradicts the
mask endpoint.

This obstruction applies to the specified threshold scheme with
$h\le t$. It does not rule out other mixtures or adaptive prefixes.
The sharp five-position examples above start at $h=3,t=1$.
