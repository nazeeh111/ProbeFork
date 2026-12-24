# What does feedback between batches buy?

Use the [calibration model](../../docs/calibration.md) with equal arm probabilities. Each fresh specimen gets its own budget. We compare precommitting every batch with choosing each batch once all previous specimens have been observed. Both controllers fix the settings **within** a specimen. Let $G_r$ be the reduction in Bayes arm error from this extra flexibility over $r$ specimens. Its contribution to the diagnostic success rate is $G_r/N$.

## Result

For $k\ge3$, feedback helps strictly exactly when $b=k+2$ and $r\ge2$. For this budget write $K=2^k$, with $H$ the number of deleted ordinary sites and $N=15K-66-2H$ rows per arm. For $k\ge7$,

$$
G_2=\frac{6}{N^2},\qquad
G_3=\frac{(12H+174)K-14H^2-124H-800}{N^3}.
$$

For all $r\ge4$ and $k\ge7$,

$$
\frac{27}{91000N}\left(\frac{7}{15}\right)^{r-4}
\le G_r \le \frac{54r}{N}.
$$

Thus for fixed $r$ the arm-error gain at two specimens has order $1/N^2$, at three it has order $k^3/N^2$, and from four on it has order $1/N$. The difference comes from posterior odds. With the usual nonconclusive signals the odds can cross the optimal last-batch threshold after three earlier specimens. With only two earlier specimens, crossing it requires a less frequent signal.

## Reduction and strictness

A batch missing any high bit is uninformative. For $b=k+1+j$, it suffices to measure the $k+1$ high bits and a fixed set of $j$ flags. Retain the high word if all flags read one. Other outcomes have identical likelihoods under both arms and can be pooled. The [channel argument](../../paper/calibration.tex) gives one retained output per high word with row counts $(m+1,m)$ or $(m,m+1)$. The excess arm determines the sign, and $m$ counts compatible common words. For positive $j$ the two signs have identical histograms. Each sign occurs $K$ times.

Budgets through $k$ give no information. For $j=0,3$ there is only one relevant batch. For $j=2$, all $m$ are zero or one. Choose a pair minimizing the number $n$ of outputs per sign with $m=1$. This channel can simulate every other pair. To reach $n'\ge n$, add one unit of common mass to each of $n'-n$ exclusive outputs per sign. The pooled output supplies these units, since it starts at $N-K-2n$ and ends at $N-K-2n'\ge0$. Repeating that pair works for all priors. One specimen alone cannot benefit from feedback between batches.

For $j=1$, the [two-trial comparison](README.md#strictness-and-prior-odds) gives $N^2G_2=3,6,12,9$ at orders $3,4,5,6$, then 6. Take an optimal precommitted plan. If each of its first $r-2$ batches observed a zero flag, the posterior is still balanced. Replace the last two batches on this event by the optimal two-trial feedback policy. Its conditional gain is at least $G_2$. Each draw has probability at least $2/27$ of all flags being zero, so $G_r\ge(2/27)^{r-2}G_2>0$.

## The last-batch threshold

Assume $k\ge7$ from now on, and take $j=1$. The following table gives the number of retained outputs **per sign** at each $m$, and the pooled mass $F$ on each arm. Subtract adjacent tail counts in the [channel table](../../paper/calibration.tex).

| Flag | $m=0$ | $m=1$ | $m=2$ | $m=3$ | $F$ |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 6 | $H+1$ | $K-8-H$ | $8K-34$ |
| 1 | 2 | 1 | 3 | $K-6$ | $8K-44-2H$ |
| 2 | 1 | 4 | 3 | $K-8$ | $8K-38-2H$ |

Flag 0 dominates flag 2. Match the sorted $m$ lists separately by sign. The flag-0 mass never exceeds the matching flag-2 mass, and pooled units fill the deficits. We can therefore restrict every choice to flags 0 and 1.

For prior weights $u\ge v$, set $d=u-v$ and $a_t=\min(v,td)-\min(v,(t-1)d)$. The improvement from using flag 1 instead of 0 in the last batch, multiplied by $(u+v)N$, equals

$$
D(u,v)=a_1-4a_2-(H+2)a_3.
$$

Indeed, a minority-sign signal saves $\max(v-dm,0)$ units over always guessing the majority, and a majority-sign signal saves zero. Sum the differences by levels. Extend $D$ symmetrically in the two weights. For $u>v>0$ flag 1 wins exactly when $u/v>9/5$. If $d\le v/2$ then $a_1=a_2=d$. Otherwise $a_3=0$ and the criterion is $a_1>4a_2$. At equality either choice works.

We will use $H\ge14$, $(H+1)^2+11<5K$ and $H<K/4$, proved below. Each sign has at least $K/2$ outputs of mass 3 and $F\ge7K$ under any flag.

## Three specimens

The common signals $m=3$ can produce odds at most $16/9$ after two draws. This falls just below $9/5$. The following calculation includes all exceptions.

Use unnormalized row counts. For $i=0,1$ sum $D(ux,vy)$ over outputs $(x,y)$ of flag $i$, with multiplicity. Write $L_i$ for the sum of positive parts and $R_i$ for the sum of the magnitudes of negative parts. Compared with repeating flag 0 for the final two specimens, the best saving in units of $1/((u+v)N^2)$ is

$$
S(u,v)=L_0+\max(0,L_1-R_0).
$$

Starting with 0 saves $L_0$ by adapting the last batch. Starting with 1 and then fixing 0 saves $L_0-R_0$ by commutation of the two fixed experiments, and adapting the last batch saves another $L_1$. The possible nonconclusive odds after the first specimen give just four comparisons.

| $(u,v)$ | $L_0$ | $L_1$ | $R_0$ or a sufficient lower bound |
|---|---:|---:|---:|
| $(1,1)$ | 12 | 2 | $\ge 6(H+1)$ |
| $(2,1)$ | $11K-50-H$ | $11K-55-2H$ | $H^2+6K-43$ |
| $(3,2)$ | $6K-32-2H$ | $6K-22$ | $\ge 3(8K-34)$ |
| $(4,3)$ | $24+6H$ | 21 | $\ge (H+5)(8K-34)$ |

For example, at $(2,1)$ the negative terms come from opposite signals with $m=2,3$, giving $(H+1)(H+5)+6(K-8-H)$. Here $L_1-R_0=5K-(H+1)^2-11>0$. Hence this row alone starts its two-stage continuation with flag 1. Its saving is $S(2,1)=16K-62-3H-H^2$. The other rows have $S=L_0$.

**Optimal first choice.** Among precommitted triples, use flag 0 throughout. To see this, put a proposed flag 1 last by commutation. For any two preceding fixed choices, the sum of $D$ over their joint outputs has positive terms totaling at most $N^2\le225K^2$, since each is at most the smaller of the two joint counts. A mass-3 signal and a pooled output in either order contribute at most

$$
-4(K/2)(7K)(H+5)\le-266K^2
$$

from two sign choices and $D(4,3)=-(H+5)$. Hence any such triple loses at least $41K^2$ units on the scale $2N^3$.

Starting with flag 1 and then choosing both remaining batches optimally cannot offset this loss. Compared with the precommitted plan $(1,0,0)$, its saving on the same scale is at most

$$
8K\cdot12+2\big[16K+3\cdot6K+K(24+6H)\big]
=212K+12KH<5K^2
$$

by the first flag's frequencies and the four values of $S$. Thus both regimes start with 0. Applying the optimal continuation after flag 0 gives

$$
N^3G_3=6(8K-34)+6S(2,1)+(H+1)S(3,2)+(K-8-H)S(4,3),
$$

which expands to the claimed formula.

## Four or more specimens

Fix an optimal precommitted plan. Require the first $r-4$ outputs to be pooled, then three successive mass-3 signals with prescribed signs. The conditional probability on either arm of the specified history class is at least $(7/15)^{r-4}(1/10)^3$, since $F\ge7K$, each chosen sign has mass at least $3K/2$, and $N\le15K$.

The sign sequence $+++$ gives odds $64/27$. Changing a final flag 0 to 1 saves $27/(91N)$ conditionally. The signs $++-$ give odds $4/3$. Changing a final flag 1 to 0 saves $(H+5)/(7N)$, at least as much. Whatever the precommitment, a feedback rule can make one of these improvements without changing other paths. This proves the lower bound.

For the upper bound compare even full within-specimen adaptation to the precommitted choice of flag 0. All exceptional off-seed deletions have low flags equal to the integer 1, so this flag minimizes common mass off the seed. Choose it there in the dominant adaptive experiment. Coupled under the same arm and specimens, the observations agree unless a seed row appears. Its probability is bounded by $54r/N$. Applying the same terminal decision on matching observations gives the upper bound.

## Size bounds and checks

Set $s=k-3$. For $4\le s<15$ the [construction](../highstarts/construction.py) gives $14\le H\le42$ and $H=14$ for $s=4,5$. This implies $(H+1)^2+11<5K$. For $s\ge15$ it gives $H=7[\binom p3+\binom{s-p}3]$, with $7\le p\le s/2$. A smaller $p$ fails the marker capacity inequality $2^{p-1}\ge\binom{s-p}3$. Convexity bounds $H+1$ by $B_s=1+7[35+\binom{s-7}3]$. Its first three values are $638,834,1086$. At $s=15$ we have $B_s^2+11<5K$ and the next two growth ratios are below $\sqrt 2$. For $s\ge17$ the ratio is at most $(s-6)/(s-9)\le11/8<\sqrt 2$. The inequality follows by induction. Since $K\ge128$, it implies $H<K/4$.

The two binomial coefficients also give $H=\Theta(k^3)$ because the larger block has length at least $s/2$. Thus $H/K\to0$ and $N/K\to15$. In the formula for $G_3$ the leading term is $12HK/N^3$, so $G_3\sim(4/5)H/N^2$.

Run the exact checks from the checkout.

~~~sh
python -BS -m tools.calibrationcheck.between
~~~

[The verifier](between.py) tabulates all precommitted flag multisets and computes the optimum with feedback by posterior recursion. It checks both interior budgets for one through six specimens across [15 orders](between.json), including all finite exceptions. It also checks each continuation value in the three-trial calculation. The small channels come from complete words through order 9. Larger orders use the tail formulas. These finite calculations complement the bounds above.
