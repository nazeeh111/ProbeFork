# What uniform replication does to a smooth score

Take $N$ names and two equally likely original settings. Replace each setting by $d$ equiprobable labels with identical predictions. Let an original leaf contain $s$ worlds and $n$ names. Its contribution to a smooth tree score with the frozen coefficients is

$$
 U_d(s,n)=3ds\tanh\left(4(2b+c)+\frac{4(a-2bn)}{ds}\right).
$$

The number of copies cancels in the physical law and the test of whether just one name remains. It need not cancel in this objective. The asymptotics are simple. Put $C=4(2b+c)$. A public tree with $L$ nonempty leaves separates the two worlds of exactly $R$ names into different leaves. Each of the other names appears once, so $\sum n=N+R$. Also $\sum s=2N$. Thus

$$
 \sum U_d=6dN\tanh C+12\,\mathrm{sech}^2 C\,[aL-2b(N+R)]+O(1/d).
$$

This follows by Taylor expansion with bounded second derivative. On a fixed finite library the remainder bound is uniform over the available trees. For $a,b>0$, if some full tree has $K=2^h$ nonempty leaves and $R=0$, every exact smooth optimum for all sufficiently large $d$ has $L=K,R=0$. This says neither that all such trees are optimal nor that the configurable test goes unused. That test can still be purchased in a cell where two settings predict the same answer for each remaining name.

## A finite guarantee at the tested multiplicity

The hand head $(3,1,-2)$ has a correct sign for any number of settings. Suppose $N=16$, $h=3$, and a tree with $L=8,R=0$ exists. For every $d\ge16$, **every** optimizer of the hand smooth score has $L=8,R=0$. In fact even rounding action scores at each local choice to integer millionths cannot overturn this conclusion in exact arithmetic.

Write $q=3-2n$. The discrepancy between $U_d$ and $12q$ is bounded by $64|q|^3/(d^2s^2)$ since
$0\le x-\tanh x=\int_0^x\tanh^2 t\,dt\le x^3/3$ for $x\ge0$. For $n=1$ the discrepancy is negative. In a tree with $R=0$ such a leaf has $s=2$, hence loses at most $16/d^2$. For $n\ge2$ the discrepancy is positive, bounded by $512 n^3/(d^2s^2)$. Put $u=2n-s$, the number of names occurring just once in this leaf. As $0\le u\le s$ and $2n=s+u$,
$$
 \frac{n^3}{s^2}=\frac n4(1+u/s)^2\le \frac{n+3u}{4}.
$$
Across the tree $\sum u=2R$. The total positive discrepancy is at most $128(N+7R)/d^2$.

Compare a tree with $L=8,R=0$ against any tree with $L=8-g$ and $R$ separated names. The first scores higher by at least
$$
 36g+24R-\frac{128(17+7R)}{d^2}\ \ge\ 36g+20.5R-8.5 .
$$
If $g+R>0$ this is at least 12. Local ties after rounding can cost at most one millionth per internal node relative to the unrounded smooth maximum, by induction over the two children. There are at most seven such nodes. This guarantee refers to ranking with exact real scores and their stated rounding. The implementation is checked separately at its numerical precision.

## A repair when the number of copies is known

Removing exact duplicate settings with equal multiplicity restores the full original decision problem. A second algebraic check keeps the expanded leaves. Transform $(a,b,c)$ into $(da,db,c+2b(1-d))$. Substitution gives exactly the original inner logit in every cell. Divide the resulting additive scores by $d$ **before rounding** to recover the original ranking and priority ties. Direct deduplication avoids cancellation from the parameter manipulation. Neither prescription by itself handles unequal setting multiplicities.
