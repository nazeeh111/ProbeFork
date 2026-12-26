# Exactly what remains undetermined one purchase earlier

Use the [depth theorem's assumptions](README.md), with **exactly** $M\ge3$ settings and $k\ge1$. We can give the full set of leaf values inducing the same maximizing trees through depth $k+1$.

**Proposition.** The indistinguishable scores through this depth are precisely
$$
 F(s,n)=\beta s+\alpha s {\bf1}\{n=1\}+g(s\bmod M),\qquad
 \alpha>0,\qquad g(-d)=-g(d)
$$
on the cyclic residues modulo $M$. In particular $g(0)=0$. There are $\lfloor(M-1)/2\rfloor$ additional free real coefficients. Every one of these perturbations cancels on every tree through that depth, up to the common shift and scale. No assumptions about ordering the nonoptimal trees are necessary.

## Unsuccessful leaves

Every fixed history of length at most $k$ has mass divisible by $M$. The two child masses of the last split are therefore negatives modulo $M$. This proves sufficiency, including trees stopping early.

For necessity first subtract $\beta s$ so that $F(Mn,n)=0$ for $n\ge2$. Such a choice is forced up to normalization by the ordinary additive splitting argument in the [proof](README.md). Write $d=Mn-s$ and consider $n\ge2$.

For a positive deficit $d$, split a tagged block with test $e$. Exactly $t$ names have copies on both sides, with each of these names contributing between 1 and $M-1$ copies to the second child. Let $d$ be the total number of those copies. We can add any number of whole names to either child, keeping each child at two or more names. Since neither child permits a success, the two residual scores sum to zero.

For each feasible first child $(s,n)$ we can take $t=\lceil d/(M-1)\rceil\le n$ and fix the second child to have $t+2$ names and $d+2M$ worlds. The same second child works for every $n$ at that deficit. Thus the first residual depends only on $d$. Denote it by $G(d)$ and set $G(0)=0$. Allowing every feasible $t$ gives
$$
  G(d)=-G(Mt-d),\qquad t\le d\le(M-1)t.
$$

At $1\le d<M$ choose $t=1$ for antisymmetry, and at $d=M$ choose $t=2$ for $G(M)=0$. For $d>M$ take $t=\lceil d/(M-1)\rceil$. Then $t-1\le d-M\le(M-1)(t-1)$. The lower inequality follows from $d\ge M+1$ and $M\ge3$. Thus $d$ with $t$ and $d-M$ with $t-1$ share the partner $Mt-d$, forcing $G(d)=G(d-M)$. Take $g(x)=G(-x\bmod M)$. Subtracting $g$ preserves every tree total through this budget. The remaining function, denoted by $f$, vanishes on every unsuccessful leaf.

## Successful leaves

Write $L(j)=f(j,1)$ for $j>0$ and $L(0)=0$. One name per tag with a split at $e$ again gives $L(j)+L(M-j)=L(M)$. The following instrument forces $2L(j)=L(2j)$ for $1\le j\le M/2$, using **one fewer** purchase than the simpler construction in the depth proof.

Use ordinary tests $A,B,P,Q$. A row in the table has $e=1$ on its active settings and zero otherwise. Let $S$ be the first $j$ settings and $T$ the first $2j$.

| Name | $AB$ | $PQ$ | Active |
| --- | --- | --- | --- |
| $p$ | 01 | 10 | $S$ |
| $q$ | 01 | 01 | outside $S$ |
| $r$ | 11 | 00 | $T$ |
| $d$ | 01 | 00 | outside $T$ |
| $w$ | 00 | 00 | all |

Add two names at each of the following ordinary words, each with the constant reading indicated.

| $AB$ | $PQ$ | Constant |
| --- | --- | --- |
| 01 | 10 | 1 |
| 01 | 01 | 0 |
| 11 | 00 | 1 |
| 01 | 00 | 0 |
| 01 | 00 | 1 |
| 10 | 00 | 1 |

The number active is independent of the setting. Use $k-1$ tag bits with the parity construction. If a batch contains $e$ and all tag bits it contains no other test. The constant active count therefore suffices. For a fixed tag call the value of $e$ before the parity flip the original reading.

The only possible public wins on a tag are $p$ and $r$ at original zero with masses $M-j,M-2j$, and $q$ and $w$ at original one with masses $M-j,M$. The competitors force $p,q,r$ to buy every tag bit and $e$ as well as $P,Q,A$ respectively. Indeed a constant-reading duplicate at the same ordinary word requires $e$, and changing one tag bit lets that duplicate appear with the same observed reading as the target. A constant-reading competitor differing in just the stated ordinary bit forces that bit too. The name $w$ needs both $A$ and $B$ by the two neighbors with constant one.

Consider the first choice among $A,B,P,Q$ on each path. The relevant history before it is fixed by tag bits and perhaps $e$. If $e$ is still unread, at most $2(M-j)$ worlds per remaining tag can win. A choice of $A$ or $B$ rules out $p,q$ by lack of budget, and $P$ or $Q$ rules out $r$ and also $w$. For the latter, even using $e$ to replace a tag bit, $w$ needs $k-1$ tag or setting readings in addition to $A,B$ to distinguish the tag copies.

If $e$ and every tag bit have been read, only one purchase remains. At most $M-j$ worlds win per tag and observed $e$. If $e$ has been read but some tag bit is missing, there are equally many tags at either original reading. The same exclusions give at most $2(M-j)$ wins per pair of tags with opposite original readings. Equivalently, allocate $M-j$ possible wins to each pair (tag, original reading) at the root. Every first ordinary choice respects its total allocation. The use of $e$ to infer a missing tag for $w$ does not evade this bound.

Both of the following policies attain the bound of $2(M-j)$ wins per tag.

* Buy the tags and $e$, choosing $P$ on original zero and $Q$ on original one. This isolates $p$ and $q$.
* Buy the tags and $A$, choosing $B$ on zero and $e$ on one. This isolates $w$ and the possible successes of $r$.

The resulting tie gives $2L(M-j)=L(M)+L(M-2j)$, hence the desired doubling identity. The bounded doubling argument in the [depth proof](README.md) forces $L(j)=jL(M)/M$. Early stopping versus perfect identification on a one-name-per-tag instrument requires $L(M)>0$. This proves the proposition.
