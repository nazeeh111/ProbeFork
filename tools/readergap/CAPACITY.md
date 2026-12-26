# When there are more names than leaves

[Reader comparison at exactly $2^h$ names](../unknowncheck/READER.md) · [Integer checks](prices.py) · [Constructions](examples.py) · [Policy replay](witness.py)

There are $N$ equally likely names and two equally likely settings, drawn independently. One binary test $e$ may depend on the setting. All responses are deterministic given the name and setting. A tree can buy at most $h$ tests using only earlier purchases and readings. Early stops are allowed.

Write $A(T)$ for the number of worlds in which a reader told the setting **at the end** could identify the name. Write $S(T)$ for the number in which the public transcript alone forces the name. Both are counts out of $2N$. Stars denote separate maxima.

**Theorem.** Put $K=2^h$ and suppose $h\ge1$ and $N>K$. Among trees maximizing $A$, choose one with the greatest public score. Then

$$
 S^*-S(T)\le 2K-4.
$$

The same bound holds if we first minimize purchases among assisted maximizers and then select the best public score. When $S^*<A^*$ it holds for **every** assisted maximizer. For every $h\ge3$ and $N\ge K+4$ there are examples attaining it under the [matched family conditions](../../probefork/generate.py). At $h=3,N=16$ seven tests suffice. For $h\ge4$ and $N=K+8$ the construction has $4h$ tests and distinct complete response words within each setting. The loss in probability is then $(K-2)/(K+8)$, tending to one, although the two separately optimized probabilities differ by only $1/(2N)$.

These hypotheses leave attainment for $r=N-K$ between one and three open here. The upper bound covers them.

## Upper bound

Write $r=N-K>0$. Each setting requires a failure leaf since there are too few leaves for all names. Hence $A^*\le2K-2$. If $S^*=A^*$, a public-maximizing tree is already assisted-optimal. If $A^*\ge2K-3$, every assisted maximizer has $K-1$ successes on at least one setting. That setting occupies every one of the $K$ leaves, forcing exactly $h$ purchases everywhere. Thus a cost tie break cannot exclude a public-maximizing tree in this case. If $A^*\le2K-4$ the bound follows immediately.

If the bound fails with $S^*<A^*$, the integer counts force

$$
 A^*=2K-2,\qquad S^*=2K-3,\qquad S(T)=0 .
$$

Call a name aligned if the two versions of $e$ give the same answer on it. Otherwise call it reversed. Let $D$ count aligned names.

* **On a public-optimal tree** there must be $K-2$ wins with two worlds, one win with a single world, and one failure. The other copy of the name at the single-world win is in the failure. Their two paths first diverge at $e$. The failure also contains both copies of $r+1$ other names. All these names are aligned, giving the same answer to $e$. Thus $D\ge r+1$.
* **On $T$** all $K$ leaves are occupied in each setting, with $K-1$ singletons and one large leaf of size $r+1$ in that setting. Every aligned name must land in a large leaf on at least one setting since $S(T)=0$. If both large leaves coincide, $D\le r+1$. Otherwise each holds at most one aligned name under the other setting. Then $D\le2\le r+1$. Thus $D=r+1$ in either case. In particular when the large leaves differ, $r=1$ and both leaves contain an aligned name.

This is already impossible for equal $e$ totals, since $K-1$ names reverse. To cover arbitrary totals, consider each first query to $e$ in $T$. Before that query each ordinary split sends the same number of names to either child across settings. The mass of a child under each setting equals its leaf count plus $r$ if it contains that setting's large leaf. Thus the two large paths coincide until $e$, if queried. At that point both take the same answer since they contain aligned names with the common answer established on the public tree. Other first queries to $e$ have no large leaf below. Consequently the child masses at every first $e$ query agree across settings. An even number of names reaching each such node must reverse, equally many each way.

Every reversed name must reach such a query. On a path omitting $e$ it would be publicly identified unless it reached a large leaf. A coincident large leaf is full of the $r+1$ aligned names. Distinct large leaves have necessarily queried $e$. Summing over the first queries therefore gives the impossible odd total $K-1$.


The argument extends to private randomization. An optimal mixture places all its mass on optimal deterministic trees. All count bounds here concern uniform worlds.

## How ties can change the conclusion

When $A^*=S^*$ an arbitrary assisted maximizer can lose the full $2K-2$. For $h\ge3$ put $N=2K$, $k=K/2$. Use reversed names $X_i,Y_i$ for $0\le i<k$ and aligned names $U_j$ for $0\le j<K$. Only $X$ gives one on setting zero, only $Y$ on setting one. Use these ordinary tests.

* Read the $h-1$ bits of $i$, returning all zeros on $U$.
* Read the $h$ bits of $j$, returning all zeros on $X,Y$.
* Read membership in $\{X_1,Y_2,U_0\}$.

For the control use the exclusive-or of the two low bits of $j$ on $U$, zero elsewhere. Pair counts agree because each ordinary test has equal numbers of positive $X$ and $Y$ responses. Unmarked partners are ordinary twins. The mark distinguishes some partners and keeps $U_0$ distinct from both names with index zero.

Buying $e$ then every bit of $i$ scores $2K-2$ assisted and zero publicly. Buying all the $j$ bits attains $2K-2$ on both objectives. The [tie example](examples.py) with 16 names verifies the two extremes at identical minimum cost. The greatest public loss under an arbitrary tie choice therefore differs from the loss that **every** assisted optimizer incurs.

## A seven-test attaining pair at depth three

Use the masks below, bit $i$ giving name $i$'s answer.

| Six ordinary tests | Setting zero | Setting one | Control |
| --- | ---: | ---: | ---: |
| 51, 197, 42769, 55015, 31677, 18233 | 15 | 240 | 27 |

The six ordinary readings tie just names 2 and 7. Either version of $e$ distinguishes every name in its own setting. The [complete census](exact.json) of $7\cdot 6^2\cdot 5^4=157{,}500$ full trees gives the following results. Padding a shorter tree with unused tests cannot lose a success.

| Criterion | Public | Assisted | Pooled cost | Number of full optima | One tree in breadth-first order |
| --- | ---: | ---: | ---: | ---: | --- |
| Assisted | 0 | 13 | 96 | 2 | 6, 0, 5, 1, 2, 4, 2 |
| Public | 12 | 12 | 96 | 30 | 2, 0, 4, 4, 4, 5, 1 |

Read the zero child first. Public success counts after forced openings 0 through 6 are $(11,8,12,10,12,10,6)$, assisted counts $(11,9,12,10,12,12,13)$. An independent recursion permitting stops returns the same scores. Maximizing $(1-\lambda)A+\lambda S$ changes the preferred tree at $\lambda=1/13$. A fourth measurement eliminates the unavoidable loss. Both optima become 26 and public success ranges from 20 to 26 among assisted maximizers.

For $h=3$ and $N\ge12$ keep rows 0 through 8, then 10, 11 and 15, and fill remaining positions with copies of row 8. The same two policies attain the same counts. The unrestricted recursion checks the 12-name case. Neither score of any fixed policy can increase by duplicating a name, since the repeated names always stay together. The assisted optimum stays at 13, so every assisted-maximizing tree on the expansion was also optimal on the 12 names and transfers zero successes. Repeated rows are aligned with zero on both versions and the control. The matching conditions are preserved.

## A growing construction

Here $h\ge4$ and $r=N-K\ge4$. Write $q=2^{h-2}$, $M=2q-1$ and

$$
 L(i)= i + q(i_0 \oplus i_1),\qquad
 F(i)=\begin{cases}L(i)&i>0\\ M&i=0\end{cases},
 \qquad 0\le i<q.
$$

Bits are numbered from zero, least significant first. The $q$ words $L(i)$ and their complements partition the $2q$ words of length $h-1$. Complementing all the low bits leaves their first two bits' parity unchanged. Replacing zero by $M$ exchanges one complementary pair. Each coordinate of $F$ has $q/2+1$ ones.

There are $K$ reversed names $(t,y,i)$, with $t,y$ bits and $0\le i<q$. Test $e$ gives $1-y$ on setting zero and $y$ on setting one. The control gives $1-t$. Also include $r$ aligned names $U$ with zero on both versions and the control.

Read $t$ and each bit of four codes. The code $B$ uses $h-2$ bits and each other code uses $h-1$.

| Code | $t=0$ | $t=1$ |
| --- | --- | --- |
| $B$ | $i$ except replace 0 by $q-1$ when $y=1$ | $q-1$ just at $(y,i)=(0,1)$, zero otherwise |
| $D$ | $F(i)$ | $M-F(i)$ |
| $P$ | $F(i\oplus1)$ for $y=0$, $M-L(i\oplus1)$ for $y=1$ | $M$ just at $(y,i)=(1,1)$, zero otherwise |
| $W$ | 0 | $i+q(y\oplus\mathrm{parity}(i))$ |

On $U$ set every ordinary answer to zero except as specified next.

* At $4\le r\le7$, give two aligned names ones in all $D$ bits. The two aligned groups have sizes at least two. Within each, complete readings tie.
* At $r\ge8$, give $p=5+(r\bmod2)$ aligned names ones in every $D$ bit. Add $\lceil\log_2\max(p,r-p)\rceil$ marker tests, all zero on the reversed names. Within each of the two aligned groups assign distinct marker words. Use complementary pairs and one leftover constant word when needed. Make each marker positive on a number of names that is **not** a power of two. This is possible since $r-p$ is odd and at least three. Choosing all zeros or all ones for its leftover gives consecutive counts starting at $\lfloor p/2\rfloor+\lfloor(r-p)/2\rfloor\ge3$. Use nonconstant complementary pairs, taking the first component of each pair in numerical order starting at one. This separates every aligned name.

The two versions match on every intersection with an ordinary test. For $B,P$ the extra one in the $t=1$ column compensates the one-count imbalance between $y$ groups at $t=0$. For $D,W$ the counts agree directly. The only ordinary tie among reversed names is $(0,0,1)$ with $(0,1,1)$. It is separated by either version of $e$ and preserved by the control. Other reversed singleton cells change their reading, so the versions cannot be reconciled by permuting names within old cells. Any remaining ties are confined to aligned names on which both versions are zero. Thus the multiplicity-stratified counts agree as well. The distinct nonconstant cuts follow from the codes. In particular $B,P$ differ at their respective marked positions in the $t=1$ block, $W$ gives all $2q$ words there and $D$ varies within both blocks. Only $D$ and the markers split the aligned names. Markers are constant on every reversed name and distinct by minimality of their width.

### Strategies

For assisted identification buy $e$. After a one, read $D$ in full. This gives the complete address $(t,i)$, which with the setting determines the name. After a zero buy $t$. At $t=1$ the low $h-2$ bits of $W$ recover $i$. At $t=0$ read $B$ in full. One orientation loses one address to $U$. The other loses the two copies of address $q-1$ while all of $U$ stays at zero. Altogether the assisted count is $2K-3$.

For public identification buy $t$. At one, $W$ identifies all $2q$ names. At zero, $P$ covers every nonzero address, with just one duplication at $M$. All aligned names have zero. This gives $2K-4$ public successes.

### Why every assisted optimum transfers zero

A tree earning at least $2K-3$ must earn $K-1$ on some setting. Call this the full setting. In that setting there is one large leaf, and every other leaf holds a singleton. At a node of capacity $b$ containing the large leaf there must be $b+r$ names, and the next test must put exactly $b/2$ on one side.

At the root only $e$ and $t$ can do so. Indeed each $B,P$ bit has $q+2$ positives, each $W$ bit has $q$, and every $D$ bit splits the aligned names while dividing the reversed names equally. A marker has non-power-of-two weight and no reversed positives.

Suppose $t$ comes first. At zero, $2q+r$ names remain. Each $B,P$ bit has $q+1$ positives and $W$ is constant. In the repeated-row construction the two groups of tied names must stay together on the path to the sole large leaf, ruling out $D$. With markers the $D$ bits have $q+2+p$ positives, strictly between $q$ and $q+r$. Thus $e$ must follow. Its positive child has $q$ names per setting and needs perfect identification on both. A single collision would already cost two successes there, in addition to at least one failure address per setting on the negative child. No remaining test bisects both positive groups. Each $D$ bit is biased on both, $B$ on one, $P$ on the other. Hence $e$ must come first.

After $e=1$ all $2q$ names per setting must be identified. After $e=0$ only $t$ can split off exactly $q$ names in the full setting. The $B,P$ bits give $q/2+1$ ones, $W$ gives $q/2$, and $D$ gives $q$ plus a proper share of $U$. The $t=1$ group must again be solved perfectly. At $t=0$ there are $q+r$ names per setting. The first remaining purchase must be $B$ or $P$. At this step $W$ is constant and $D$ either separates tied groups or has $q/2+1+p$ positives with $p<r-1$. Each of $B,P$ splits one of the settings into $q/2+1$ and $q/2-1+r$, both larger than $q/2$. Thus the overall assisted count cannot exceed $2K-3$. Equality requires every leaf to be occupied on both settings. Reversed names take different paths in the two settings and none can be identified publicly.

For repeated rows the aligned names are permanently tied. In the distinct case it remains to show that they stay together. At a node of capacity $b\ge2$ on their path in the full setting, assume they still share a node with the large leaf. This is true initially at $e=t=0$. There are $b$ reversed names there. Earlier $B,P$ queries have all given zero. The remaining indices form an affine binary subspace, possibly with one point deleted. Indeed on $y=0$ only $P$ can change a linear answer, changing the all-zero address at $i=1$ to all ones. On $y=1$ only $B$ can do so, at $i=0$. Deletion of one vertex is impossible since $b+1$ is not a power of two. Thus each affine bit on the surviving space has $0,b/2$ or $b$ positives, with at most one further positive from any such replacement.

No marker can split off $b/2$. A $D$ bit contributes $p$ aligned positives plus $0,1,b/2,b/2+1$ or $b$ reversed positives. Neither side has size $b/2$ because $p,p+1$ are not powers of two and $r-p$ is odd and at least three. Only $B,P$ remain. If their zero side containing $U$ has size $b/2$, the positive side must have $b/2+r$ reversed names. The only possibility is all $b$ reversed names, with $r=b/2$. Then $U$ alone needs a perfect tree. No marker or $D$ bit bisects that power-of-two population, and all other tests are constant there. Consequently the large leaf must remain on the zero side with all of $U$. This proves the induction. Every aligned name fails publicly as well.

All assisted maximizers have public score zero. Since $S\le A$, no public policy can beat $2K-4$. Thus the two policies give the entire undominated deterministic frontier of $(S,A)$, namely $(0,2K-3)$ and $(2K-4,2K-4)$. Maximizing $(1-\lambda)A+\lambda S$ switches between them at $\lambda=1/(2K-3)$.

These are extremal controls. They give no estimate of how frequently the loss occurs in a random bank.
