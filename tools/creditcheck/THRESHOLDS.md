# When extra evidence demotes correct reports

This is a post-design check of [the evidence-priority theorem](../../paper/incentives-proof.tex). We discovered the extra finite examples below while auditing the proof. They have no role in selecting training systems, checkpoints or reported contrasts. All payoffs here are totals over uniformly weighted rows. A fixed reader correctly handles singletons and every unresolved record, and gives an invalid report on a conclusive tie. The count checkpoint at seed 101 has that pattern for all noiseless histories of one through four purchases. For larger budgets we assume this behavior.

Write $c$ for the number of rows conclusive under an ideal reader, $p$ for the number actually certified, and $r=2p-c$ for the signed score. Utility differs from $r+\lambda c$ by a constant on each panel. A **strict threshold** means every exact maximizer gives priority to $c$ when $\lambda$ exceeds the threshold. At equality at least one less informative policy also maximizes utility. This is a statement about the optimization problem with that reader fixed.

## Audit of the original thresholds

[The independent calculation](utility.py) enumerates every allowed schedule in the small arbitrary-reader examples. In particular it includes voluntary stops and redundant second measurements. It checks the published critical price at, just below and just above the threshold as rational numbers.

For the original large constructions we compute the largest pair $(c,r)$ in lexicographic order for every first action, compressing the complete signatures with their multiplicities. Let $M=2^b$. The largest pair is $(M,-M)$. Every integer $j=0,\ldots,M-1$ also admits $(j,j)$, which is optimal at $c=j$. Read the first $b-1$ bits of the ordinary $y$ block. Of the $M/2$ prefixes, all except the all-zero prefix contain two singleton candidates and no other rows. The last $y$ bit identifies both. At the all-zero prefix it identifies exactly one. Read the last bit on any desired combination of prefixes and stop elsewhere. These schedules attain every asserted lower row count. This gives the entire upper frontier independently of the producer's frontier recursion.

## A smaller witness for each budget

For any $b\ge 2$ let $M=2^b$ and $N=2M$. Use $b$ ordinary bits $y$ and $b-1$ bits $x$, plus a tag.

* The $M$ singleton rows have tag zero, one row per $y$. Give them $x_i=y_i\oplus y_{b-1}$ for $i=0,\ldots,b-2$.
* The remaining $M$ rows comprise two copies per $x$, all with tag one and $y=0$.

To certify any doubleton, all $x$ bits are necessary. A single $y$ test in place of the tag cannot suffice. At each $x$ the two singleton candidates have complementary $y$ values. To certify a singleton, $b$ linearly independent measurements on the $y$ cube are necessary. Buying the tag precludes this.

Consider the prefix of $x$ purchases before a tree first departs from that block. With $t$ bits left to buy, a prefix has $2^t$ rows of each kind. A tag purchase can resolve only doubletons. A $y$ purchase leaves all doubletons inconclusive, costing at least one of at most $2^t$ leaves. At most $2^t-1$ singletons can then succeed. Summing over the partition by such prefixes shows that every count-optimal tree certifies exactly the $M$ rows in doubletons. Buying all $y$ bits instead certifies $M-1$ singletons. The critical weight is $2M-1$.

Extra copies of the $y=0$ singleton allow **any $N\ge 2M$**. That row cannot be certified even before duplicating it. With the tag there are too few bits to locate it in the $y$ cube. Without the tag its full responses agree with $x=0$ in the doubleton group. Adding copies neither changes any successful case nor creates new ones. This improves the population requirement for the budget-specific lower bound at budgets two, three and four. For $b\ge5$ the original construction already achieves the information-theoretic minimum $N=2M-1$ permitted by that bound.

## Minimum population for attaining the budget threshold

The least population at which the strict threshold can equal $2^{b+1}-1$ is **eight at $b=2$ and $2^{b+1}-1$ at every $b\ge3$**. Here the budget is an upper bound on the number of binary tests. These are worst-case instances with the fixed tie-only error pattern.

The general per-row bound limits the threshold to $N$. To attain seven on seven rows at $b=2$, the binding lower and higher trees would have to differ by one conclusive row and by one point of signed score on every row. Thus the lower tree succeeds on all singleton rows and leaves every other row inconclusive. The higher tree resolves every non-singleton and no singleton. The counts must be three and four. The four leaves of the lower tree must comprise three singleton leaves and one unresolved leaf containing all four non-singleton rows. Those four rows must form two distinct pairs, since a single full class would already be conclusive. Keep the branch of the first test that certifies two singletons. On the other branch replace the final test by a separator for the two pairs. At least one pair is resolved in addition to the two retained singletons. This contradicts the assumption that even the best signed tree among count maximizers certifies no singleton. Hence seven rows cannot suffice. The preceding construction uses eight.

At $b=3,4$ the following finite witnesses meet the lower bound. Take two blocks of $b$ bits $(y,x)$. Use one row at every $y=1,\ldots,M-1$ and assign the listed $x$ values in order. At $y=0$, include two identical rows per listed doubleton address.

| $b$ | Singleton $x$ values, in $y$ order | Doubleton $x$ values |
|---|---|---|
| 3 | 0, 1, 2, 2, 1, 0, 0 | 3, 4, 5, 6 |
| 4 | 14, 14, 2, 13, 1, 0, 12, 12, 0, 1, 13, 2, 12, 12, 0 | 3, 4, 5, 6, 8, 9, 10, 15 |

[The finite checker](minimum.py) computes a pair $(c,p)$ in descending lexicographic order at each partial reading. An empty or unresolved stop earns $(0,0)$. A terminal class of size $d$ earns $(d,\mathbf{1}_{d=1})$. Each further test adds the two child values. Maximize over tests still available. There are 223 and 1,658 visited partial readings respectively, including the root and empty cells. Each forced opening in $y$ gives $(M-1,M-1)$ and each in $x$ gives $(M,0)$. Thus the signed endpoints differ by $2M-1$ at a one-row cost. The count reporter from seed 101 gives these exact endpoints on the two fixed batches. For $b\ge5$ the paper already proves attainment at the minimum. Together with the preceding construction, every population from each minimum onward attains the bound.

## Two matched instruments have different thresholds

Now take $b\ge3$ and $N=2M$. Keep the two types of row, including the $b-1$ coordinates of the repeated words. Write the $x$ block as $(e,x_1,\ldots,x_{b-2})$. The only change is to $e$ on the singleton rows. Both settings use $x_i=y_i\oplus y_{b-1}$ for $1\le i\le b-2$. Give the singleton rows one of the following readings.

$$
e_B=y_0\oplus x_1\oplus\cdots\oplus x_{b-2},\qquad
e_A=e_B\oplus y_{b-1}.
$$

The doubletons retain their $e$ bit throughout. Removing $e$ makes pairs of doubletons coincide. Either measurement splits these old classes in exactly the same way. An optional balanced control gives $x_1$ on doubletons and $y_0$ on singletons. It leaves the old classes intact.

**What matches.** Every labeled law through order $b-1$ agrees, even within each stratum of full class size. In a set containing $e$ at most $b-2$ other tests were specified. At least one of the $b-1$ disjoint groups $\{y_0\}$ and $\{x_i,y_i\}$ is untouched. Flipping that group's $y$ bit on singleton rows flips either reading of $e$ and leaves all other selected bits unchanged. On the doubletons there is no change. At order $b$ even the profiles can differ. Buying $x$ and $y_0$ gives groups of sizes one and three in A, versus two and four in B.

**What a fixed design can do.** All $x$ and the tag resolve $M$ tied rows, giving $r=-M$. All $y$ bits resolve $M-1$ singletons, giving $r=M-1$. Any singleton success needs $b$ independent tests on the $y$ cube, so a tag purchase prevents it. Any doubleton success requires all $x$. In A the two singleton rows at each $x$ still have complementary $y$, so the tag is necessary for a doubleton. In B each $x$ has two associated singleton rows with equal $y_0$ and complementary values for all other $y$ bits. The extra test $y_0$ can certify a doubleton only if those two singleton rows have $y_0=1$. The pair then stays unresolved. Thus a fixed subset cannot beat the two displayed endpoints under any nonnegative weight. In both arms the best fixed utility switches at $2M-1$.

**What adaptation changes.** The preceding prefix argument still applies to A. In B, measure $y_0$ first. On one, complete $y$. On zero, measure every $x$. This yields $M/2$ singleton successes and $M/2$ resolved doubleton rows. Its signed total is zero.

To see that B cannot improve this among count maximizers, start after any prefix of $x$ tests. With $t$ purchases left there are $2^t$ candidates of each kind. A first change to the tag or to any $y_i$ with $i>0$ obeys the old bounds. If only one test remains, $x$ is known. Measuring $y_0$ then either isolates the doubleton or does nothing. Otherwise a change to $y_0$ sends exactly half the singletons to each side, because the map $y_0=e\oplus x_1\oplus\cdots\oplus x_{b-2}$ depends on every bit of $x$. The one branch can resolve at most $2^{t-1}$ singletons.

On the zero branch, $h=t-1$ unknown $x$ bits remain. As long as one keeps measuring $x$, the tag-one candidates comprise two copies per residual address. As long as $h>0$, the tag-zero candidates occupy exactly half the addresses, again with two rows each. Measuring all $h$ bits resolves $2^h$ rows of doubletons. A switch to anything else before finishing $x$ makes every remaining doubleton unattainable. A nonempty leaf has to contain some such row, so at most $2^h-1$ singletons can be certified there. This argument applies at any intervening $x$ prefix, with the corresponding remaining $h$. Thus every count maximizer on the zero branch resolves exactly $2^h$ rows in doubletons. The original prefix can reach at most $2^t$ resolutions, with at most half of them singleton rows at equality. Summing gives the desired upper bound $c\le M$ and $p\le M/2$ whenever $c=M$.

Both arms therefore have the same optimal conclusive count $M$, the same maximal signed return $M-1$ and the same best fixed utility for every $\lambda\ge0$. Their **adaptive critical weights are $2M-1$ in A and $M-1$ in B**. At any larger common weight, A's exact optimum gives zero verified diagnoses. B's yields verified diagnoses on one quarter of the rows. Maximizing the ability to certify can be substantially worse for the number actually certified.

**Seven-test variant.** At $b=3$, append $x_1\oplus\mathrm{tag}$ to both menus. It provides the same coordinate as $x_1$ up to a fixed polarity within each group. The order-two matching proof groups the new bit with $x_1,y_1$. Before a first purchase outside the $x$ block one may use this coordinate instead of $x_1$. Using both recovers the tag and costs two purchases, which prevents any singleton success. Conditional on just one version, the uniform fibers on $x$ are unchanged up to a polarity and the parity relation on the singleton rows still uses every coordinate. The prefix argument and the bounds persist. This variant realizes both thresholds with 16 rows, seven tests and three purchases, the dimensions used in training.


## A replay on the seven-test design

Use [the optical or circuit example](README.md#optional-integration-exercises). Test 1 reads the tag. Tests 0 and 6 read $x$, and tests 2, 3 and 4 read $y$ in that order. Test 5 is the alternative first $x$ bit. The following numbers use the **same** frozen count reporter trained with seed 101. All quantities are totals over 16 cases.

| Instrument and policy | Conclusive $c$ | Verified $p$ | Invalid $c-p$ | Signed $r$ | $r+32(c-16)$ |
|---|---:|---:|---:|---:|---:|
| Either, buy 2, 3, 4 | 7 | 7 | 0 | 7 | −281 |
| Either, buy 0, 6, 1 | 8 | 0 | 8 | −8 | −264 |
| A, start with 2 and adapt | 4 | 4 | 0 | 4 | −380 |
| B, start with 2 and adapt | 8 | 4 | 4 | 0 | −256 |

For the adaptive policy, buy 3 and 4 on a one and 0 and 6 on a zero. The first policy maximizes signed return. The second maximizes evidence-priority utility in A. The fourth does so in B. This is an example where rewarding evidence increases the number of conclusive histories but reduces the number of valid diagnoses.

The [finite checker](paired.py) enumerates all fixed subsets within budget, tests the labeled equalities in both class-size strata and solves each forced adaptive opening. The [optional compiler test](devices.py) checks the prediction of every mechanism under the base menu, both detector settings and a resolution-preserving control.



The [second construction](PROFILED.md) retains every fixed profile, including the complete class sizes of each cell. A [separate variance check](BASELINE.md) uses the seven-test pair above.
