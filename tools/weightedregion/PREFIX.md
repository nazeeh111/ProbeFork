# A forbidden boundary interval with a fixed prefix and named certificates

Fix an integer $W\ge2$. Suppose both arms have class size at most $W$,
only one column $e$ changes by name, and each fixed batch resolves the same names on
both settings. Assume the usual order-$k$ labeled agreement and deadline
$k+1$. The total width is arbitrary. Let $C_0$ be the best pooled count
score when the first $k$ tests form a **fixed** batch. The last purchase
still sees the conditional counts and is fully adaptive. Keep $R,M,C$
as unrestricted optima. If fewer than $k$ tests exist, take $C_0=C$.

Put $A=\max(2W,W+3)$, $D=3W(A+1)+2$. Then
$$
 \min\{2y,\ W/(16A)-2y\}
 \ \le\ D\left[ W-2Wx-2(W+3)y+(W+3)(C-C_0)/N\right].
$$
Consequently, if $C-C_0=o(N)$, a limiting point on the weighted
boundary $x+(1+3/W)y=1/2$ must have either $y=0$ or
$$
 y\ge W/(32A).
$$
Reaching a boundary point with $0<y<W/(32A)$ would require a positive
asymptotic advantage from early adaptivity in the count score. The result leaves that adaptive case
open. No fixed-profile hypothesis is needed.

## Reducing to the good cells

Assume at least $k+1$ tests, since otherwise the result is immediate.
Use the best fixed prefix $S$. In a cell write $r,m,c$ for the local
optima, $u=m-r$, $v=c-m$, and $n$ for the number of names on each arm.
The [one-cell inequality](../../paper/masks.tex) gives a nonnegative integer
$f=Wn-Wu-(W+3)v$. Define
$$
 G=WN+WR+3M-(W+3)C_0
  =\sum f + W(R-\sum r)+3(M-\sum m).
$$
All terms on the right are nonnegative. The total mass $B$ of
positive-slack cells is at most $(A+1)G$. In fact $u$ and $v$ cannot
both be positive, $u\le2W$ and $v\le W$. Thus $n\le A+f/W$.

Call an occupied zero-slack cell good. Good cells have two possible forms.

* $X$: two full classes per arm, with disjoint sets of splitters.
  Here $r=n$ and $m=c=2n$.
* $Y$: four full classes of weights $W,1,1,1$ per arm. Here
  $r=m=W$ and $c=2W$. A test $i$ isolates the A heavy class and
  splits the four B classes two and two. A test $j$ does the reverse.
  Orient both so the respective heavy isolations have answer 1.

The equality arguments are in [NAMED.md](NAMED.md). At a $Y$ cell
call the case where both heavy words read 11 on $ij$ exceptional.
Let $z_*$ count such cells, choosing one pair of isolators in each cell.

When any good cell exists, $e\in S$. Otherwise the surviving names are
identical in both settings, and fixed named certifications give the
same last-action rewards on both arms. Buy $S\setminus\{e\}$.
For either presumed answer $a$ of $e$, follow the original good
cells with that answer. In each $Y$ cell, buying $i,e$ gives at
least $2W$ pooled successes across the two answers of $e$. Indeed all
$W$ names isolated on A must be certified on B in the opposite
detector cell. In an exceptional cell, buying $i$ and then $e$ if
positive or $j$ if negative gives at least $2W+2$, by the crossing
argument of [NAMED.md](NAMED.md). In an $X$ cell, an A splitter
resolves all $n$ names on A and none on B, giving at least $2n$
across both detector answers by the same named condition. Averaging
the two policies for $a=0,1$ gives
$$
 R\ge \sum_{X,Y} r+z_*,\qquad z_*\le G/W+2B.
$$

## A small polynomial witness for every other $Y$ cell

Fix one nonexceptional $Y$ cell at assignment $b$ to $S$. There is
a count discrepancy on adding some one test. The nonzero discrepancy
table on that extension is proportional to parity, since all projections
through $k$ vanish. Thus **every** assignment to $S$ is occupied.

For an assignment $a$ and a specified reading $F$ on $q$ payload tests
outside $S$, define $[F]\!(a)$ as the difference of the two numbers of
names satisfying that reading in cell $a$, multiplied by
$(-1)^{|a|+|b|}$. This agrees with A minus B at $b$. As a function on
the Boolean cube of $a$, it has real multilinear degree at most $q-1$.
Indeed the unmultiplied function has zero Fourier coefficients on all
sets of size at most $k-q$ by labeled agreement, and parity complements
the index set. In particular all single-test differences are constants.
The convention $[i=1,j=0]$ refers to this signed quantity, including
the parity factor. All payload orientations stay fixed across the cube.

We exhibit a polynomial nonzero at $b$, zero on every $X$ cell, of
degree at most four. After possibly exchanging arms and test labels,
the two heavy readings on $ij$ are either $10,11$ (asymmetric)
or $10,01$ (symmetric).
Write $d=[i=1]$, so $[i=0]=-d$.

**Row $i=1$**

In the first case put $s=j$, so $d=-1$.
The two A unit sites at 01 are distinct, and the two B unit sites at
00 are distinct. The $i=1$ sites are A heavy 10, B heavy 11 and
B unit 10. In the second case $d=W-2$. Pick $s$ distinguishing
the two B unit sites at 10, oriented so A's heavy 10 gives $s=0$.
In either case
$$
 v_1=[i=1,s=1],\qquad P_1=v_1(d-v_1)
$$
has $P_1(b)\ne0$ and degree at most two. Wherever nonzero, this
row has at least two classes across the two arms and $s$ varies
among them. In the second case $v_1(b)=-1$.

**Row $i=0$**

In both cases choose a test $t$ distinguishing the
two A unit sites at 01. In the second case orient it to be zero
on B's heavy 01. Write
$$
 u=[i=0,t=1],\qquad q=[i=0,j=1],\qquad w=[i=0,j=1,t=1].
$$
At $b$ we have $w=1$. Each of
$$
 u(-d-u),\qquad (-d)w-qu
$$
has degree at most two and vanishes if at most one class across both
arms occurs in this row. The second expression is a determinant of
signed masses. In the first case it equals $1-2u$ at $b$, nonzero by
integrality. In the second case $q(b)=-d$. If $d>0$ the determinant
is nonzero unless $u(b)=1$, and then the first expression is nonzero.
Choose a nonzero expression at $b$ for $P_0$. In the remaining case
$d=0$ use $P_0=w$ itself. Since the row's signed total vanishes,
a nonzero $w$ also requires at least two classes.

### A fourth-degree witness

The product $P_0P_1$ suffices unless an $X$ cell
with both factors nonzero is possible. Such a cell has exactly two
classes across the two arms on each answer to $i$. Since splitters
are disjoint, $i$ must be constant on each arm with opposite answers.
Then $|d|=n\ge2$. Thus the asymmetric case $d=-1$ and the symmetric
case $0\le d\le1$ are already covered. In the remaining symmetric
case $d=W-2\ge2$ let
$$
 \ell=[s=1],\qquad L=[t=1],\qquad v=[i=1,s=1],\qquad z=[i=1,t=1].
$$
Here $v=v_1$. The first two quantities are constant and the last two
are affine in the prefix word. If either constant has absolute value greater than $d$, no such
$X$ cell with $n=d$ is possible, so $P_0P_1$ again suffices.

For the rest orient each $X$ cell so the positive and negative arms are
those given by the parity normalization. In this paragraph $u,v$ denote signed masses. The discrepancy on $i=1$ is
the positive number $d$. Therefore one of the following holds.

* If $i$ splits the positive arm, the other arm is constant zero.
  Exactly one positive class of mass $d$ gives $i=1$. Thus
  $v,z\in\{0,d\}$.
* If $i$ splits the negative arm, the other arm is constant one.
  A single negative class of mass $d$ gives $i=0$. Thus
  $v\in\{\ell,\ell+d\}$ and $z\in\{L,L+d\}$.
* Otherwise $i$ separates the arms and $n=d$. The test $s$ is constant
  on at least one arm, so $v\in\{0,d,\ell,\ell+d\}$.

Consequently $v(v-d)(v-\ell)(v-\ell-d)$ vanishes on every $X$ cell.
At $b$ we have $v=-1$. Since $|\ell|\le d$, this witness works unless
$\ell=-1$. Exchanging $i,j$, $s,t$ and the two arms together gives
the same conclusion unless $L=1$. Indeed the reversed $v$ is
$-[j=1,t=1]$, which equals $-1$ at $b$.

It remains to handle $\ell=-1,L=1$. On every $X$ cell
$v\in\{0,d,d-1,-1\}$. The value $-1$ requires the second case above,
since the third case has only positive mass on $i=1$. This gives
$z\in\{1,d+1\}$. The value $d$ requires the first case,
giving $z\in\{0,d\}$. The third case cannot give $v=d$ since the
full positive mass $d$ at $s=1$ would imply $\ell\ge0$. Put
$$
 H=\frac{d-v}{d+1},\qquad
 P=v(v-d+1)(z-H)(z-H-d).
$$
For $v=-1$ we get $H=1$ and for $v=d$ we get $H=0$. Thus this
polynomial vanishes in all the $X$ cases. At $b$ we have $H=1$ and
$z=L-u\le1$ because $u=1+\alpha-\beta$ for bits $\alpha,\beta$
on the two light 00 sites. Also $z$ equals $W$ times a bit minus
two bits, from the heavy 10 and two opposite light 10 sites. Thus
$z\ne1$ for $W\ge4$. This gives $P(b)\ne0$.

The witness in every case has degree at most four after multilinear
reduction. A nonzero such polynomial is nonzero on at least $1/16$
of the assignments, by fixing all variables outside a highest-degree
monomial. This excludes $X$ on at least $2^k/16$ assignments.

## Finishing the bound

Return to the local gains $u=m-r$, $v=c-m$. If there is no
nonexceptional $Y$ cell then
$$
 C-M\le W(B+z_*)+(C-C_0)\le DG.
$$
Otherwise write $K=2^k$. By the witness at least $K/16-B$ cells are
$Y$, since all are occupied. Also $N\le AK+B$. Hence
$$
 C-M\ge \sum v-G/3\ge W(K/16-B)-G/3
 \ge WN/(16A)-DG.
$$
The first estimate uses $(W+3)(C-C_0)\le G$. The second uses
$W(1+1/(16A))(A+1)+1/3\le D$. Combining the two alternatives and
dividing by $N$ proves the claim.

## Reproduction and review

The quartic construction above came from a second in-project derivation
during review. [degree4.py](degree4.py) checks its four cases by direct
integer evaluation. A separate implementation in [prefix.py](prefix.py)
enumerates bit masks for the classes, selects each witness at its
distinguished $Y$ cell and tests its zero set on compatible $X$ cells.
It also covers the asymmetric case and the small values of $d$.
These are finite tests, separate from the proof.

~~~sh
python3 -BS -m tools.weightedregion --only prefix degree4
~~~
