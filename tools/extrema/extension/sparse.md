# Sparse replication can erase, preserve or create a gap

Start with a [matched seed](README.md) of width $m=k+3$ and budget $m-2$. Use the last test as the changed column. Write $A,B$ for the two sets of uncanceled words and $H$ for their common background. Each changing old signature occurs once in each arm, with opposite last bits. Write $V=|A|=|B|$ for the trade volume per arm.

For every $r$-bit auxiliary word $z$, take the $A$ words on even slices and the $B$ words on odd slices in arm zero, interchanging them in arm one. Place $H$ on the zero slice only. This amounts to masking the changed bit by the parity of $z$ on the uncanceled rows. Both arms have $V2^r+|H|$ rows. The probes consist of the original tests and the individual bits of $z$, in any order, with budget $m+r-2$.

The old columns still align by old signature and auxiliary word. The old doubleton in $H$ remains on the zero slice and both arms still refine to singletons. A subset missing an auxiliary bit has the same labeled counts by cancellation. A subset containing all auxiliary bits sees the original seed on the zero slice and a pure residual support on every other slice. Subtracting the same common counts from both seed laws gives labeled agreement on up to $k$ original probes in each pure slice. Also, complementing the changed test interchanges the pure supports and hence preserves every cell-size profile. Thus the labeled laws agree through $k+r$ and all indexed profiles agree.

## Examples

For **minimum volume** $V=2^k$, the [deferral argument](scaling.md) gives equal optimal adaptive values once $r\ge2$ with this single common slice. At $r=1$ both behaviors occur. The spectrum seed goes from counts $(7,6)$ to $(14,14)$, while the switch seed goes from $(5,4)$ to $(14,13)$. The 22-row seed with support masks 4021742809 and 4021939414 reverses from $(2,1)$ to $(9,10)$, then ties at $(26,26)$ with two added bits.

Larger changes permit different behavior. Use the [finite enumeration's support masks](../README.md), where bit $w$ of each integer marks a complete five-bit word $w$ and coordinate four is the changed test.

| Support masks | $V$ | Seed counts | Certified counts after lifting |
| --- | ---: | --- | --- |
| 3385041724, 3376194499 | 8 | 4, 3 | $8\cdot2^r-4,\ 8\cdot2^r-5$ for $r\ge0$ |
| 3664235964, 3644772069 | 6 | 2, 2 | $6\cdot2^r+4,\ 6\cdot2^r+5$ for $r\ge2$ |

The second seed also ties at $(11,11)$ for $r=1$. The two families have $8\cdot2^r+8$ and $6\cdot2^r+14$ rows respectively. Their gaps in certification probability therefore shrink as $r$ grows.

## A finite cutoff for a fixed seed

Fix a partial assignment $p$ on the seed tests with $d$ seed tests unasked. Let $r$ auxiliary bits remain and suppose every observed auxiliary bit was zero. A positive observation removes $H$ entirely. The remaining budget is $d+r-2$. Count a loss for each row in a nonsingleton leaf.

For $r\ge1$ and nonnegative budget let $P_p(r)$ be the minimum loss without the common rows. Either arm has this loss because flipping an unobserved auxiliary bit interchanges the pure tasks. Write $E_{p,a}(r)$ for the excess optimal loss after adding the compatible common rows in arm $a$. Removing rows cannot increase the minimum loss. Adding one row to a fixed tree destroys at most one prior singleton and loses at most the new row itself. Consequently

$$
0\le E_{p,a}(r)\le 2|H|.
$$

### Pure scaling

For $d\ge1$ and $r\ge1$,

$$
P_p(r)=2^{r-1}P_p(1).
$$

The pure task repeats each conditional one-bit seed row over $2^{r-1}$ assignments whose auxiliary parity is its one-bit answer. Reading $r-1$ auxiliary bits first allows any one-bit policy to be replayed with the last auxiliary answer adjusted by parity. Conversely, simulate the first $r-1$ requested auxiliary bits with independent fair bits. If the last is requested, one paid measurement on the one-bit seed determines it by parity. Replay the other seed tests as paid measurements. Any successful path reads at least $r-1$ auxiliary bits, since flipping any two unread bits preserves the transcript. Hence it uses at most $d-1$ paid measurements. Truncate the simulation just before it would exceed that one-bit budget. Every successful path still certifies its seed row, since every compatible seed row extends to a lift with the observed auxiliary answers. Conditioning on the simulation coins gives the bound for adaptive interleavings. This is the [full parity-lift argument](../../../docs/hierarchy.md) applied after the seed assignment.

For $d=0$ use only $r\ge2$. A surviving pure seed word gives a single parity class of size $2^{r-1}$ and none of those rows can be certified in $r-2$ tests. Without a pure word the loss is zero. In either case $E_{p,a}(r)=0$, since a fully specified seed word cannot be both common and uncanceled. Define the normalized pure loss $\lambda_p$ to be $P_p(1)$ for $d\ge1$ and the indicator of a surviving pure seed word for $d=0$. Then $P_p(r)=2^{r-1}\lambda_p$ for $r\ge2$ in both cases. This avoids a one-bit problem with negative budget at $d=0$.

### Excess losses stabilize

For $d\ge1$ and $r\ge2$, an auxiliary bit first has excess $E_{p,a}(r-1)$. Its positive child is pure, and the two pure optima sum to $P_p(r)$. For a seed test $j$ let $p_0,p_1$ extend $p$ by its two possible answers and put

$$
D_{p,j}=\lambda_{p_0}+\lambda_{p_1}-\lambda_p.
$$

This integer is nonnegative because forcing a first choice cannot improve the pure optimum. The excess after choosing $j$ is

$$
E_{p_0,a}(r)+E_{p_1,a}(r)+2^{r-1}D_{p,j}.
$$

Take the minimum over these choices and the auxiliary choice. Choose $R\ge2$ with $2^{R-1}>2|H|$. For $r\ge R$ every positive penalty costs more than the maximum possible excess. Induct on $d$, starting at $d=0$. The child excesses for all zero-penalty seed choices are constant from $R$ on. Thus each new excess is the minimum of the preceding excess and a fixed list. Applying that minimum twice makes no further change, so $E_{p,a}(r)=E_{p,a}(R)$ for all $r\ge R$.

At the root, the difference in certified counts depends only on these excesses, since total size and pure loss agree. For the five-test seeds $|H|\le24$ because at least four of the 16 old signatures change. Hence $R=7$ suffices. The [direct checks](audit/direct.txt) give the initial values and pure counts through seven bits for both examples. Pure counts double thereafter and excess losses stay fixed, proving the formulas for every larger $r$.

## Finite tally and verification

For each row below, count ordered pairs of distinct five-test supports satisfying strict refinement and the matching conditions. The last three columns count pairs with unequal adaptive optima. The final column gives the count at **each** $r\ge2$ by enumeration through seven bits and the cutoff.

| Volume $V$ | Matched pairs | $r=0$ | $r=1$ | Each $r\ge2$ |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 14,633,352 | 439,040 | 380,160 | 0 |
| 6 | 1,224,288 | 16,896 | 19,968 | 29,952 |
| 8 | 3,348,900 | 34,816 | 34,816 | 34,816 |
| 10 | 284,256 | 0 | 0 | 0 |
| 12 | 100,080 | 0 | 0 | 0 |

The [materialized checks](sparse_verified.txt) compare full subset profiles, labeled laws, old-column alignment, strict refinement and the local Oracle through three auxiliary bits. [The recurrence](sparse.py) scores the same seeds through nine bits. The [main search](sparse_seeds.cpp) evaluates all 19,590,876 ordered matched pairs up to the symmetries of the [earlier enumeration](../README.md). It stops after two bits for volume four and seven otherwise. See [the tally](sparse_seeds.txt).

The [independent search](audit/sparse_tally.cpp) constructs trades by joining signed half-cubes, compares projected histograms and iterates the excess-loss recurrence through seven bits for every volume. Its [counts](audit/sparse_tally.txt) agree. The [direct solver](audit/direct.cpp) also materializes all five named examples and their pure supports through seven bits. In its [output](audit/direct.txt), seed IDs 0–4 denote spectrum, switch, reversal, the six-change example and the eight-change example, respectively.

Run `python3 -I -S -B tools/extrema/extension/sparse_verify.py` for the materialized examples and the recurrence. The full sparse check includes both enumerations. Run it from the repository root.

```sh
python3 -I -S -B tools/extrema/extension/reproduce.py sparse
```
