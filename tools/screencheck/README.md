# How many public diagnoses can an informed reader conceal?

[Generate a circuit or grating](./__init__.py) · [Replay the proof](./__main__.py) · [Exact counts](bounds.json) · [Hardware replays](physical.json) · [Without a distance condition](../unknowncheck/READER.md)

Imagine designing a sequence of four measurements for an assistant who can inspect the final instrument setting. Now remove that access and demand a diagnosis from the transcript itself. With 16 candidate faults, **every perfect assisted strategy can fall from 32 to 8 conclusive trials out of 32**. Changing the sequence can restore 29. Both choices use all four measurements on every case.

These are sharp results on constructed instruments. Their hypotheses differ from the seven-test [learning study](../../experiments/unknown/PROTOCOL.md), which has only three purchases for 16 names and allows tied complete words.

## Exact bound

Draw one of two settings and one of $N=2^h$ names independently and uniformly. Only the binary response at test $e$ may change with setting. The controller sees both complete prediction tables in advance, with aligned names. Within a trial it sees only its own purchases and their noiseless results. Allow $h$ purchases with no repeats or intermediate rewards.

For a tree $T$, let $A(T)$ be the probability that the name is unique **given the setting at submission**, and $S(T)$ the probability that every compatible world has the same name using just the public transcript. Maxima are denoted by stars. Write $S_A=\max_{T:A(T)=A^*} S(T)$. This asks how many names the best possible choice among all assisted optima could identify publicly. Let $D$ be the number of names giving the same $e$ reading on both settings.

**Theorem.** Suppose $h\ge4$ and $A^*=1$. For each even $4\le D\le N-4$, the largest possible loss $S^*-S_A$ is
$$
 1-\frac{D+3/2}{N}.
$$
Equality holds with $3h-2$ tests meeting the [matched-family requirements](../../probefork/generate.py). The optimal deterministic tradeoff has just two points. Here scores are counts out of $2N$ trials.

| Objective | Public $S$ | Assisted $A$ | Purchases on each trial |
| --- | ---: | ---: | ---: |
| Prove the name from the transcript | $2N-3$ | $2N-2$ | $h$ |
| Prove the name given the setting | $2D$ | $2N$ | $h$ |

Every assisted-perfect tree on the attaining instances reaches the second point. Maximizing $(1-\lambda)A+\lambda S$ selects the assisted point for $\lambda<2/(2(N-D)-1)$, the public point for larger weights and both points at equality. No expenditure tie break separates them. Independent randomization allows their mixtures.

**Why this is sharp.** A perfect assisted tree needs $N$ distinct leaves under each setting. Every leaf therefore holds one world of each setting. Both copies of every aligned name follow the same path and must be identified publicly. This gives $S_A\ge D/N$. Public perfection implies assisted perfection and zero loss. Otherwise at least three worlds fail publicly. To see this, let $b$ count failing nonempty leaves, $t$ the shortfall of occupied leaves from $N$, and $u$ the number of successful leaves with a single world. All other successful leaves hold two worlds. The number of failures is $2(b+t)+u$. With just two failures the sole failing leaf would hold both copies of the last name, a success.

With exactly three failures, all $N$ leaves are occupied. There is one single-world success and one three-world failure. The latter contains both copies of one name and the remaining copy of a second. Its assisted reader fails on just the two worlds sharing a setting. Every assisted-imperfect tree misses at least two worlds. This proves the claimed frontier whenever both bounds are attained with every assisted-perfect tree identifying exactly $D$ names publicly. All $N$ occupied leaves force depth $h$ everywhere.

### Interpretation of the distance screen

Equal column totals imply an even number of differences. If the two columns must differ in at least $d$ positions **under either choice of polarity**, then both $D$ and $N-D$ are at least $d$. At $3\le d\le N/2$ the sharp loss is obtained by putting $D=2\lceil d/2\rceil$ in the theorem. The generator's four-position screen therefore gives $1-11/(2N)$. Without the screen the [sharp result](../unknowncheck/READER.md) is $1-4/N$. The gap is about transferring a policy between readers. The separate difference between the two optimal probabilities is just $3/(2N)$ in the construction here.

## Device construction

Write $L=N/2$, $R=L-4$, $V_i=\{0,\ldots,2^i-1\}$ and $U_i=V_{i+1}\setminus V_i$. Use two integer codes $a,b$ for each name $j$. The setting-zero reading appears in the last column.

| $j$ | $a$ | $b$ | $e_0$ |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 1 |
| 2 | 1 | $R$ | 0 |
| 3 | $L-2$ | 3 | 1 |
| 4 | 2 | 1 | 0 |
| 5 | $R$ | 2 | 0 |
| 6 | 2 | 2 | 1 |
| 7 | $R$ | 1 | 1 |

For $j\ge8$ use $b=\lfloor j/2\rfloor$, $a=b$ except replace $R$ by 3, and $e_0=j\bmod2$. A reversal changes $e_1$ to $1-e_0$. Other names keep $e_1=e_0$.

* If $N-D\ge6$, reverse names $4,5,6,7$ and the first $q=(N-D-4)/2$ outer pairs $(8,9),(10,11),\ldots$. A marker $m$ on outer names is the low bit of $j\oplus b$. On the first eight it is zero except at 4 when $q$ is odd.
* If $N-D=4$, reverse only $4,6,8,9$. Exchange $b(6)$ and $b(7)$ in the displayed table. Take the complementary marker on outer names, and set the marker on the first eight precisely at 5 and 6.

Measure each of the $h-1$ bits of $a$ and of $b$, membership in each $U_i$ for $3\le i<h$, membership in $F=\{3,5,6,7,8\}$, the marker, and the special test $e$. A control instrument replaces $e$ by the indicator of the top shell after exchanging $L$ for 5.

### Matching

The two code columns agree in value between settings for each named specimen. Among reversed names they have the same multiset on the $e_0=0$ and $e_0=1$ sides, separately for $a$ and $b$. This follows from the table and the outer pairs. Shell memberships also match. On $F$ the reversal at 8 balances the extra reversal with $e_0=1$ among the first eight. The marker selects one per outer pair, alternating which side. For odd $q$ the reversal at 4 balances the excess at 9. With four reversals the marker selects 6 and 8 from them. Thus every ordinary test has the same intersections with both $e$ columns. Marginals and all pair counts agree.

Only 0 and 1 have identical ordinary words. The offered test separates them on either setting and the control preserves them. This also gives the required class-size stratification, and a reversal on an ordinary singleton precludes reconciling the settings by reordering names within ordinary classes. All tests vanish at 0, ruling out complementary duplicates. The code bits are distinct within each code. Across codes, different bit indices differ on the outer ranks other than $R$, or on the first eight names, and corresponding bits differ at the exchange $R\leftrightarrow3$. All code bits have odd support and are positive on name 2 or 3. Shells and the marker vanish on both these names. $F$ differs from any code bit positive on 3 by its pattern at 4 through 7. The special test alone separates 0 and 1. The control meets the first eight names just at 5 and cannot equal a shell, a code bit or the marker. These checks give the nondegenerate distinct cuts.

### A perfect assisted strategy

Read $e$. If it is zero, read every bit of $a$. If it is one, read every bit of $b$. Under either setting these chosen codes cover $0,\ldots,L-1$ exactly once at that answer. A reader who knows the setting therefore identifies every specimen.

Now suppose a perfect tree starts elsewhere. As long as the survivors are $V_i$ in both settings, every next split has to bisect each of them. For $i\ge4$ the only such ordinary test is the top remaining shell $U_{i-1}$. Each code bit has odd count there, $F$ has count five, smaller shells are too small, and the marker has at most $2^{i-1}-2$ positives. Follow a negative shell reading to $V_{i-1}$.

If the tree now buys $e$ at a proper prefix $V_i$, take its zero branch. For each setting, both code multisets are $0,\ldots,2^{i-1}-1$ with 3 replaced by $R$. The low bits are biased since $R$ complements 3 in $h-1$ bits, and high bits are too rare. On setting zero the marker has at most $2^{i-2}-1$ positives here. On that same setting the flag $F$ has one when $i=3$ or two when $i\ge4$. Only $U_{i-1}$ can bisect both sides for $i\ge4$, again allowing descent. At $i=3$ no ordinary test works.

If the tree instead reaches $V_3$ without $e$, only $F$ bisects that set. Its negative child is $\{0,1,2,4\}$. No ordinary bit bisects these four names and $e_0$ is positive only at 1. This rules out every perfect start except $e$. After that start, each reversed name reaches different leaves in the two settings. Each of those leaves contains a different name from the other setting. Hence precisely the aligned names succeed publicly.

### A public strategy

Descend by shell membership until the specimen belongs to a shell $U_i$ or only $V_3$ remains. In a shell, read the low $i-1$ bits of $b$ and then the marker. This identifies the name. Within $V_3$ measure $F$. On a positive result, read bit 1 of $a$ and bit 0 of $b$, replacing the latter with the marker for the four-reversal case. These two bits distinguish $3,5,6,7$.

On a negative $F$, read $e$. For $e=1$, bit 1 of $a$ distinguishes 1 from 4. For $e=0$, bit 0 of $a$ isolates 2. The remaining leaf has exactly the two copies of 0 and one copy of 4. This proves all but three trials.

At three purchases the matching conditions yield a smaller sharp maximum of $1/4$ with four aligned names. See [the proof and the attaining circuit](EDGE.md).

## Reproduce

~~~sh
python -BS -m tools.screencheck
python -BS -m tools.screencheck --physical
python -BS -m tools.screencheck.edge
~~~

The [bounds file](bounds.json) contains 486 records, one per even alignment count at budgets 4 through 9. Each lists $h,D$, test width, switch weight, and the two triples (public successes, assisted successes, total purchases). The check executes both policies on every world, checks action consistency and verifies the split obstruction. It also computes the entire undominated frontier by an [independent recursion](../unknowncheck/reader.py) for all 18 instances at budgets four and five.

The second command requires Icarus Verilog. It checks 3,504 digital and 3,504 grating responses across four different cases using separate interpreters. These are simulations. No user device is needed.

~~~python
from tools.screencheck import family
from probefork import UnknownOracle

f = family(h=4, aligned=4, device="grating")
tables = tuple(p.compile() for p in (f.left, f.right))
for target in ("assisted", "specimen"):
    print(target, UnknownOracle(tables, target=target).value(4))
~~~
