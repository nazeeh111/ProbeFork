# A constant price for the opening at every order

Here even the joint histogram of **all** fixed-batch flags and every $k-1$ observed bits fails to determine the first action. We give two versions. The second excludes every signed permutation of the tests. The [finite inputs](premises.py) and [checks](evidence.py) use exact arithmetic. This argument is separate from the Lean results.

## Statement

Let $k\ge2$, $d=k-2$, $L=2^d$, $N=36L-2$ and $h=k+1$. There is a pair with $N$ distinct, equiprobable binary words per instrument. Only the last test changes. All named fixed diagnoses, every fixed profile, labeled laws through order $k$, and the level-4 reports of the [information hierarchy](README.md) through order $k-1$ agree.

Instrument A has the unique best opening 0. Instrument B has the unique best opening 1. For $d\ge1$ the optimal count is $11L/2-2$ on either arm. Committing to the other opening leaves exactly $5L-2$ even with perfect continuation. Every other opening has count at most $5L-2$. At $d=0$ the corresponding counts are four and three. Thus the optimal common opening on a fair pair loses

$$
\begin{cases}
1/68 & d=0,\\
L/(4N) & d\ge1
\end{cases}
$$

in mean certification probability. Either value exceeds $1/144$. An equal mixture of 0 and 1 gives the same worst-arm regret. Only this first decision is restricted. The experimenter can learn the setting for free before acting again. No claim of optimality of the constant over all pairs is needed.

## Construction

Use the seven-test `opening7` seed in [the data](./__init__.py). Denote its first six tests by $u,v,y,a,b,c$ in that order. The last test is $e$. An ordinary site is the integer with those first six bits, least significant bit first. The marked version, `pinned8`, inserts an additional ordinary test $r$ before $e$. It is one exactly on the sites

$$
32,35,43,48,56,57,59.
$$

These sites have unchanged readings on $e$, and $r$ vanishes on every name that changes.

For the core, make the [parity lift](README.md) with $d$ tags and $e$ masked by their parity. These $d+1$ bits are the shares. Add $d$ further tests, called code bits, all zero on the core. Finally add two names for each **nonzero** $d$-bit code. They have sites 57 and 58, respectively. Both have all tags zero and final reading one, in both settings. Both also have $r=1$ in the marked version. Their six ordinary readings are

| Site | $u$ | $v$ | $y$ | $a$ | $b$ | $c$ |
|---|---:|---:|---:|---:|---:|---:|
| 57 | 1 | 0 | 0 | 1 | 1 | 1 |
| 58 | 0 | 1 | 0 | 1 | 1 | 1 |

There are $34L$ core rows and $2(L-1)$ additional rows. The width is $2k+3$ without the marker and $2k+4$ with it. The [generator](./__init__.py) puts the code bits after the tags and before the last test. A code purchase counts exactly like every other measurement.

### Why the matches survive

The base cases are directly checked on every fixed subset. The parity lift preserves their matches by the [joint flag argument](README.md). On the larger pair the labeled counts still match through $k$ because the added rows are the same on both arms. On the unmarked design, interchanging $u,v$ maps the entire support of A to B. That fact alone would not guarantee matching at the same indexed batches. The following argument uses the unchanged tests and the form of the changed rows.

In a fixed projection with a code bit equal to one, only added rows occur. In cells where every bought code bit reads zero, exactly the same set of nonzero codes contributes at each of the two sites. Among core rows, only the four changed seed singletons at the ordinary sites $1,2,5,6$ contribute to any labeled discrepancy. The contributions of changed doubletons cancel. Each singleton has $u\ne v$, $a=b=c=0$ and $e_A=v\oplus y$ before masking. A discrepancy requires all the shares, $y$, and at least one of $u,v$. If any of $a,b,c$ is bought, or the marker is bought, the contributions lie in different cells from every addition. Otherwise, on the projection of interest, the two supports including additions are related by a permutation of the projected words.

- With both $u,v$ purchased, interchange them.
- With just one purchased, complement that reading. The diagonal sites $u=v=0$ and $u=v=1$ have the same multiplicities at each $y,e$ before the lift. The two off-diagonal groups exchange on switching instruments.

This verifies every fixed profile, including all projections where the marker is omitted. The second item uses equality on the projection that omits $a,b,c,r$. The complete diagonal groups do not have to be identical there before projection.

No added row changes the fixed flags of a changed core name. If some code bit reads one, no core name is present. Otherwise, with the marker unmeasured, the added row agrees on all purchased bits with an unchanged core row at that same ordinary site, with tags zero and $e=1$. A conflicting added row would already have had a conflicting core witness. If the marker is measured, the added rows cannot be in a changed name's cell. The unchanged core names keep matching flags across the two instruments since their individual readings agree and the added rows are the same. A new name's flags also agree. When a core witness at its site is absent because of the marker, only unchanged core rows remain compatible. When the witness is present the new name cannot be isolated.

Before adding rows the changed core names have matching joint reports by subtraction of the unchanged names. This remains true when the extra code columns are appended to the core as constants. Since their flags do not change after adding the new rows, their joint reports still match. The other names contribute identical reports individually.

## Optimality proof

Write $U=u,V=v$ on A and $U=v,V=u$ on B. We give one argument for both versions and both settings. All counts below are per instrument. The asserted seed values can be obtained by summing the optimal single-test values on two children and maximizing over the second test at each first response. The [finite checker](premises.py) uses this full enumeration.

### Facts about the seed

No seed name can be isolated with two tests. The two child optima with two purchases remaining are as follows. The marker entry applies to the marked pair.

| Opening | After 0 | After 1 |
|---|---:|---:|
| $U$ | 2 | 2 |
| $V$ | 1 | 2 |
| $y$ | 0 | 2 |
| $a$ | 0 | 2 unmarked, 3 marked |
| $b$ | 2 | 1 |
| $c$ | 0 | 0 |
| $r$ | 2 | 1 |
| $e$ | 2 | 1 |

After $U=0$ only $e$ can attain two. Any other second purchase permits at most one. Every single-test outcome contains at least five names. Starting from any of

$$
U=0,\ U=1,\ V=0,\ V=1,\ y=0,\ b=1,\ e=1
$$

each remaining test gives at least three names on **each** outcome. Starting from $r=1$ each second-test cell is empty or has at least three names. These statements can also be checked directly on the masks.

In the core any successful path must buy at least $d$ shares. With exactly $d$, each compatible seed row has one extension, so three ordinary purchases are needed. With all $d+1$, at least two ordinary purchases are needed. Thus any path buying even one code test can never isolate a core name.

Regard the first $d$ requested shares in order as free tape bits for the purpose of **upper bounds on core successes**. The last share costs a seed purchase and reveals $e$ up to the known parity. If $t\le d$ shares have been bought, put $R=L/2^t$. Each compatible seed row has $R$ extensions. With ordinary tests also prescribed and no wasted purchases, the most remaining core successes are the seed continuation value times $R$. With all shares bought the corresponding factor is one and the seed history also includes $e$. This is the parity argument applied in a subtree. A code test on a prefix carrying core names may be ignored for the upper bound, since its result there is constant.

### An optimal tree starting with U

For $d=0$ the seed table suffices. Suppose $d\ge1$ and write $M=L-1$. Each $U$ branch has $M$ added names.

On $U=1$ ask $b$. At $b=0$ ask $y$ and at $b=1$ ask $V$. In either case a last reading of one resolves a seed name. Read all tags to resolve its copies. On $b=1,V=0$ instead buy all code bits. Every nonzero result identifies one added name. This attains the upper bound $2L+M$ on that side.

In the seed, on $U=0$, buy $e$ and then ask $a$ after zero or $y$ after one. A positive final reading in either case is conclusive. For $d=1$ use this strategy with the tags, giving $2L$ successes, since the additions have $e=1,y=0$. For $d\ge2$, first read two tags on this side. If either is positive, buy the remaining tags and execute the optimal seed strategy. If both are zero, buy all $d$ code bits and identify the $M$ additions. These alternatives earn $3L/2+M$ together. This is also $2L$ at $d=1$.

For the upper bound on $U=0$, follow the common extra-row path until the first action other than one of the $d$ free shares. An early stop cannot improve the count. If $t$ free shares have been purchased, at most $2(L-R)$ core successes are available off this path. Relative to the remaining $2R$ core successes available without additions, we bound the extra gain.

- Buying a code bit immediately kills the core. At most $\min(M,4R-1)$ new names can be identified. There are only $4R$ leaf slots, and at least one must contain core names. The gain is at most $\min(M-2R,2R-1)\le(M-1)/2$.
- Buying an ordinary test permits at most $R$ core successes by uniqueness of the seed choice. All new names on this side enter the same child, with at most $2R-1$ slots available to them. The gain is at most $\min(M-R,R-1)\le(M-1)/2$.
- Buying the paid share requires $R=1$. Both children have at least three seed names. One purchase remains and earns at most one in each child, for no gain.

Thus $U=0$ earns at most $2L+(M-1)/2=3L/2+M$. Adding the two sides gives exactly $11L/2-2$.

### Alternatives to U

Every ordinary opening other than $U$ earns at most $3L$ on the core, and at most $2M$ more on new names. A code opening earns nothing on the core. Opening with $V$ attains $3L+2M=5L-2$. On $V=1$ use $b$ then $y$ or $U$, using the code bits on $b=1,U=0$ as above. On $V=0$ buy $U$. If $U=0$, test $a$ and buy the tags to resolve the isolated case and all its copies. If $U=1$, buy the code bits. This collects one further core success per tag and the other $M$ additions.

We now bound openings with a share. Set $H=L/2$. On the first share, the branch without additions earns at most $4H$. On the branch with additions there are $H$ copies per seed row, $4H-2$ added names and $8H$ leaf slots. We show a bound of $6H-2$ here. This suffices since $10H-2=5L-2$.

1. A code purchase earns at most $4H-2$ in total.
2. A purchase of $U$ or $V$ splits the extra names evenly. Each resulting child has $4H$ slots, $17H$ core names and $2H-1$ additions. A code bit now permits at most $2H-1$ successes. Any other test sends all the additions to one of two children with $2H$ slots each. The extra-free one yields at most $H$ core successes. For a free share this follows from the two-purchase bound of two on $H/2$ copies. For an ordinary test, or the paid share at $H=1$, it follows from the three-name lower bound and one effective seed purchase left. The child containing additions still contains more than $2H$ core names. At most $2H-1$ leaves can isolate anyone. Each of the original two children therefore earns at most $3H-1$.
3. Any remaining non-code choice sends all the additions to one child. The other child earns at most $2H$ by the seed table or the free-share calculation. For $a,c$ the branch without additions has zero value, so even using all $4H$ slots on the other branch suffices. In the remaining cases the child with additions has $4H$ slots. A code test earns at most $4H-2$. Any other next test either leaves an empty child, or places more than $2H$ core names on each side. In either case at most $4H-2$ successes result. For $y,b,r$ or the paid share use the seed cell lower bounds above. A free share splits the core evenly, with at least five names per original outcome before the division. If the preceding query was itself another free share, an ordinary test or a paid share has at least $5H/2$ core names per outcome. A further free share has $34H/4$ per outcome. An empty child at $r=1$ comes from a constant ordinary test, which sends the additions to the other side as well.

This bound is attained. Buy two shares. For $d\ge2$, the three answer pairs absent from the new rows each permit $4L/4$ core successes by simulating the seed optimum with the remaining shares. On the remaining pair buy $U$ and all $d$ code tests to resolve the $2M$ additions. At $d=1$ the second share reveals the seed $e$. The opposite branch from the additions has $e=0$ with two seed successes, and the first-share branch without additions has four. The same code rule yields two more.

This accounts for every possible opening and proves the formulas.

## Excluding signed relabelings

In the marked version a permutation and independent polarity flips taking A to B would have to map the unique optimal test $u$ to $v$. The smaller marginal counts on $u,v,y,a,b,c,r$ are

$$
18L-1,\quad18L-1,\quad6L,\quad10L-2,\quad14L,\quad16L,\quad14L-2 .
$$

For $d>0$ the shares have smaller count $17L$ and the code bits have smaller count $L$. At $d=0$, $e$ has smaller count 16. Thus only $u,v$ are balanced, and $y,a,b,r$ must be fixed with their original labels. The marker has $14L-2$ ones. Within those marked rows, $u$ has $8L-1$ ones and $v$ has $6L-1$. Hence exchanging $u,v$ would require complementing both. But on the nonempty cell $r=1,y=0,a=1,b=0$ one always has $u=v=1$, by the site list. The required operation would give two zeros. This contradiction excludes any signed permutation.

## A second check valid for every depth

The [affine calculation](affine.py) gives a separate upper bound without the case analysis on particular opening letters. The ordinary live-set recursion handles $d=0,1,2$. For all $d\ge3$, write $X=2^{d-3}$, so $L=8X$. Each pair of integers $(a,b)$ in the `affine_bounds` receipt represents the upper bound $a+b(X-1)$. The entries correspond to the ordinary openings in order, one share and one code test. For a choice between actions, taking coordinatewise maxima of the two coefficients is safe since $X\ge1$.

Expand a partial tree until three ordinary tests have been bought, three shares have been bought, a code bit is bought, or the additions disappear. If $j$ ordinary tests and $t$ shares have been bought so far, each current seed row has $R=2^{3-t}X$ extensions and there are $P=2^{3-j}R$ leaf slots left. Every additional site still present has $M=8X-1$ copies. Until reaching the cut, the next share sends all additions to one side and divides each seed row equally. Its actual label is immaterial. An ordinary test partitions the seed rows and additional sites by their bits. A test constant on all remaining names can be omitted. A cell with an addition before the cut contains several names, so stopping there earns zero.

- Without additions, use $R$ times the seed optimum with $3-j$ purchases left.
- Buying a code bit rules out every core success. For $x$ active additional sites, either $xM$ or $P$ minus the indicator of core presence is an upper bound. The implementation chooses the one with smaller slope, preferring supply at equality.
- At $t=3$ or $j=3$ with an addition still present, use $P-1$. Indeed, the total remaining population cannot equal $P$. At $t=3,j=0$ all 34 seed rows are present, and at $t=3,j>0$ even one site's additions exceed $4X\ge P$. At $j=3$ we have $P=R$, so a single surviving seed row together with additions exceeds $P$. Without core survivors, the only case in which $xM\le P$ is $t=0,x=1$, giving $xM=P-1$.

Summing child bounds and then taking the coordinatewise maxima gives $(42,44)$ for $U$ and at most $(38,40)$ for every competitor, with the latter pair at $V$ and the share action. These bounds equal $11L/2-2$ and $5L-2$ respectively. The explicit trees above show the required equalities. This calculation is over a fixed finite state space independent of $d$. It does not extrapolate from a fitted sequence of depths.
