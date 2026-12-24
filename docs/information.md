# A simultaneous gap for certification and information

**Claim.** For every $k\ge 2$, two binary menus differing only in the upgraded test, with unit costs, $16\cdot 2^{k-2}$ uniform hypotheses and singleton complete responses, have equal labeled laws through order $k$ and equal cell-size multisets on every indexed subset. At budget $k+1$ adaptivity helps in one arm and gives no improvement in the other for all three criteria below.

| Objective | Adaptive A | Adaptive B | Best fixed, either arm |
| --- | ---: | ---: | ---: |
| Certification probability, maximize | $4/16$ | $3/16$ | $3/16$ |
| Expected information gain in bits, maximize | $k+1$ | $k+1-\delta$ | $k+1-\delta$ |
| Expected posterior number of hypotheses, minimize | $2$ | $9/4$ | $9/4$ |

Here $\delta=\tfrac18\log_2(27/16)\approx0.09436$ bits. Policies optimize each criterion separately. Certification and the two uncertainty objectives can prefer different final tests. A stronger statement holds for every strictly convex cost of cell size, with the cost summed over leaves.

The test count $k+3$ is minimal for these gaps. With $k+2$ tests, a depth-$k$ prefix leaves only two binary coordinates. Every subset of their four possible words admits an optimally balanced final split. Its best convex cost, like its best certification count, is a function of its size alone. The labeled $k$-test laws therefore determine each adaptive optimum. With fewer tests the full menu is affordable.

## Seed

Bit strings list the responses in row order starting at row zero. The first four tests are common. The last is available in configuration A or B.

| Test | Responses | Column mask |
| --- | --- | ---: |
| $a$ | `0101100010110011` | 52506 |
| $b$ | `0011010001111111` | 65068 |
| $c$ | `0000110000001111` | 61488 |
| $d$ | `0000001111111111` | 65472 |
| $e_A$ | `1001100101010101` | 43673 |
| $e_B$ | `0110100101010101` | 43670 |

The four old tests give eight singleton cells and four doubletons. The last test resolves every doubleton in both arms. Only rows 0 through 3 change. They form the four assignments to $(a,b)$ with $c=d=0$, and on these rows $e_A=[a=b]$, $e_B=[a\ne b]$. Every subset omitting one of $a,b,e$ therefore has identical labeled counts. The only remaining subsets have the following common profiles, where exponents denote multiplicities.

| Subset | Profile |
| --- | --- |
| $a,b,e$ | $1^2,2^4,3^2$ |
| $a,b,c,e$ or $a,b,d,e$ | $1^8,2^4$ |
| All | $1^{16}$ |

## A short proof for all strictly convex cell costs

For a tree with leaf sizes $s_i$ define $C_F=\sum_i F(s_i)$, allowing empty leaves, where $F(0)=0$ and $F$ is convex. Filling out the tree to the budget by distinct measurements cannot increase this cost. Posterior entropy and posterior set size correspond to $F(s)=s\log_2 s$ and $F(s)=s^2$ respectively, followed by division by the row count.

Both $a$ and $e$ split the seed 8 against 8. Each of $b,c,d$ splits 6 against 10. After $a$ or $e$, only the other one splits either child 4 against 4. Within the four cells of $(a,e)$ the one-counts are

| $(a,e)$ | $(b,c,d)$ in A | $(b,c,d)$ in B |
| --- | --- | --- |
| 00 | 3,2,2 | 2,2,2 |
| 01 | 2,1,3 | 3,1,3 |
| 10 | 2,1,3 | 3,1,3 |
| 11 | 3,2,2 | 2,2,2 |

In A ask $a,e$, then $c$ if the answers agree and $b$ otherwise. This gives eight cells of size two, the global minimum $8F(2)$ by convexity.

In B a first split of 6 against 10 gives four leaves per side. Balancing each side as evenly as possible gives a lower bound $2F(1)+4F(2)+2F(3)$. For an 8 against 8 first split each child must have a nonuniform four-leaf profile. To obtain a uniform child, its second test would have to be the other of $a,e$. One of its resulting four-row cells then has counts $(3,1,3)$, so no last test can split it evenly. Among nonuniform nonnegative integer four-vectors of sum eight the most balanced is $(1,2,2,3)$. Indeed, repeatedly transfer a unit from a largest part to a smallest until the next transfer would make the vector uniform. Each transfer weakly decreases a convex sum. The same lower bound follows. It is attained in either arm by the fixed subset $a,b,e$, establishing the fixed optimum as well. The two adaptive costs differ by $2(F(1)+F(3)-2F(2))$, strictly positive for strictly convex $F$.

## Certification check

The following table gives the largest number of certified rows obtainable with one purchase left after each pair of tests. Within a string the four entries correspond to responses 00, 01, 10, 11 in the displayed test order. In a cell of size $s$ with $u$ positives on a candidate test, its score is $[u=1]+[s-u=1]$. Maximize this over the three remaining tests.

| Tests | A | B |
| --- | --- | --- |
| $a,b$ | 1011 | 1011 |
| $a,c$ | 0101 | 0101 |
| $a,d$ | 1011 | 1011 |
| $a,e$ | 1111 | 0110 |
| $b,c$ | 0101 | 0101 |
| $b,d$ | 1110 | 1110 |
| $b,e$ | 1101 | 1101 |
| $c,d$ | 0020 | 0020 |
| $c,e$ | 0011 | 0011 |
| $d,e$ | 1101 | 1101 |

Sum within each first outcome and optimize the second test independently. The forced-root counts in order $a,b,c,d,e$ are $(4,3,2,3,4)$ and $(3,3,2,3,3)$. In A, ask $a,e$, then $b$ on agreement and $c$ otherwise. This certifies four rows. The fixed subset $a,b,d$ certifies three rows in both arms, which is optimal because B cannot exceed three even adaptively and the fixed profiles match. This example has common optimal roots. For a separate simultaneous information and certification gap with disjoint optimal certification roots, see [the fourteen-row witness](../tools/extrema/README.md).

## Lifting the convex optimum

Put $r=k-2$ and add independent bits $z_1,\ldots,z_r$ to every seed row. Replace $e$ by $e\oplus z_1\oplus\cdots\oplus z_r$. The new probes and this masked probe are the $r+1$ shares. Every proper subset of shares is uniform independently of the seed row. Observing all shares is equivalent to observing $e$ and $z$. This gives the stated matching and refinement properties, and the [seed simulation](hierarchy.md) preserves optimal adaptive and fixed certification probabilities.

For convex costs one must also control policies that spend a fourth seed measurement and leave some auxiliary uncertainty. Complete a deterministic tree to depth $3+r$, and simulate the first $r$ distinct share requests using a tape of $r$ independent fair bits. Charge one seed measurement for each ordinary test and for the last share. Stop the simulation immediately after the third charged measurement. This point exists on every full path. A fixed tape gives a depth-three seed tree.

At a stopped prefix let $s$ be the number of seed rows consistent with the charged answers and $j$ the number of tape bits used. Precisely $q=2^{r-j}$ lifted rows extend each consistent seed row. If the last share has already been charged, $j=r$ and $q=1$. There are at most $q$ descendant leaves, since only $r-j$ purchases remain. Padding with empty leaves as needed, convexity bounds their combined cost below by $qF(s)$. The same prefix occurs for exactly $q$ tapes. Summing over prefixes therefore bounds the full cost below by the sum of the costs of the $2^r$ simulated seed trees, at least $2^r$ times the seed minimum. A fixed lifted order gives a fixed paid seed order. Reading all auxiliary bits first and then using a minimizing seed policy attains both bounds. Randomization cannot improve them.

Consequently the two optimal convex profiles repeat $2^r$ times in the lift. For the entropy objective the exact integer products $\prod_i s_i^{s_i}$ at the seed are $65536$ and $186624$. The sums of squares are $32$ and $36$. Dividing the base-two logarithm of the product or the square sum by the row count gives the stated expected posterior quantities. The entropy of the uniform prior is $4+r$ bits.

## Reproduction

Run `python3 -I -S -B tools/extrema/witnesses.py` from the repository root. It checks the old alignment and every labeled law and profile required here, then routes every row through all $5\cdot4^2\cdot3^4=6480$ complete depth-three trees per arm. The string of tree tests is breadth-first, zero child first. The first score is the negative of the certified count. The [recorded output](../tools/extrema/witnesses.txt) includes other examples from [the row-count study](../tools/extrema/README.md). The [executable realizations](realizations.md) implement the same responses using ideal masks and circuits.
