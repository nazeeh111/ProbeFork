# When do matched menus have different optimal adaptive costs?

The gap extends beyond a particular success rule. This construction gives an exact answer for any convex cost of the number of candidates left at a leaf. The [width theorem](width.md) sharpens it to each finite number of tests and gives the most compact instrument for a given list length.

## Statement

Let the mechanism be uniform over distinct binary response words. Each experiment reads a column at unit cost. Write $s$ for the number of rows at a leaf. For a discretely convex $F$ on the nonnegative integers with $F(0)=0$, minimize the sum of $F(s)$ over leaves. Divide by the number of rows for a per-mechanism loss. A realized cell of positive size $s$ incurs loss $F(s)/s$ on its rows. Convexity is imposed on $F$, the cost of the whole cell. Define

$$
D_F(r)=F(r-1)+F(r+1)-2F(r).
$$

**Theorem.** Fix $k\ge 2$. Over all finite widths, the initial labeled laws through order $k$ together with the cell-size multisets of every indexed fixed subset determine the optimal adaptive cost at budget $k+1$ **if and only if** $F$ is affine on the positive integers.

More precisely, for every integer $r\ge2$, two menus differing in a single test satisfy both matching conditions, yet give the following results at budget $k+1$. Both configurations split every old tie into singletons. There are $2^{k+1}r$ rows and $k+3+\lceil\log_2(r-1)\rceil$ tests.

| Minimum cost per row | Arm A | Arm B |
| --- | ---: | ---: |
| Adaptive | $F(r)/r$ | $F(r)/r+D_F(r)/(4r)$ |
| Fixed batch | $F(r)/r+D_F(r)/(4r)$ | $F(r)/r+D_F(r)/(4r)$ |

Each cost is optimized separately. For $r=2$ this reduces to [a pair with sixteen seed rows](information.md) on which the optimal certification probability also differs. The certificate reward itself lies outside this convex family.

### Why the distinction matters

* Use $F(s)=s\log_2s$ with $F(0)=0$ for expected posterior entropy. At $r=2$ the adaptive gain over fixed design in A is $\tfrac18\log_2(27/16)$ bits, about 0.09436 bits, at every order.
* Use $F(s)=s^2$ for expected posterior set size. The difference in optimal expected size is $1/(2r)$.
* A list of up to $q$ guesses can cover at most $\min(s,q)$ rows per leaf. Its number of misses is $F(s)=(s-q)_+$. For every $q\ge2$, taking $r=q$ yields a gap of $1/(4q)$. For $q=1$, the optimal adaptive guessing probability agrees across the two menus. Both arms can benefit equally from adaptation, as in the [eight-row example](minimum.md#why-a-final-conditional-law-can-matter). This statement concerns the maximum expected number guessed correctly, independent of how one supplies the row decoder.

## Proof

### Single guesses and affine costs

For distinct words, a final binary test can turn a cell of size $s$ into at most $\min(s,2)$ nonempty leaves. This is attained because two distinct survivors must differ on some remaining test. Complete paths to depth $k+1$ with distinct tests, unless the full menu is already affordable. Fix any depth-$k$ adaptive prefix. Its cell sizes are determined by the labeled counts of the corresponding at most $k$ measured columns. Maximizing the sum of $\min(s,2)$ over prefixes thus determines the best number of nonempty leaves, including after forcing any given first test. A maximum a posteriori decoder guesses one row correctly per nonempty leaf.

If $F(s)=as+c$ for $s\ge1$, convexity at one implies $c\le0$. Total cost is $aN+cL$ where $N$ is the row count and $L$ the number of nonempty leaves. The preceding argument handles this entire class. If instead $F$ is non-affine on positive integers, there is an $r\ge2$ with $D_F(r)>0$. The rest of the proof constructs a gap at that $r$.

### An eight-row extension of the seed

Use the [sixteen rows](information.md) with columns in order $a,b,c,d,e$. Give those rows tag 0. For each tag from 1 through $r-2$, append the following eight common rows to both arms.

~~~text
00000  01100  00011  01011  10010  11010  11001  10101
~~~

Each bit of the tag is an additional test. There are $\lceil\log_2(r-1)\rceil$ tag bits, zero if $r=2$. A bit is 1 on at most $\lfloor(r-1)/2\rfloor$ tags, because the codes are a consecutive prefix starting at zero. Every full row is distinct. Removing $e$ leaves at least the four original ties.

### Matching all static profiles

The difference is confined to the four original rows with tag zero and $c=d=0$ on which $(a,b,e)$ runs through opposite parities. Any projection omitting one of $a,b,e$ has identical labeled counts. On a projection containing all three, only cells with selected tag bits and selected $c,d$ equal to zero can differ. For each triple word write $h$ for the smaller original count between the two arms and $g$ for the number of appended rows at one tag having that triple and the required zeros. These are all the possibilities, with repetition.

| Other original columns required to be zero | Multiset of $(h,g)$ on either parity of the triple |
| --- | --- |
| None | $(1,1),(1,1),(2,1),(2,1)$ |
| $c$ | $(0,0),(1,1),(1,1),(1,1)$ |
| $d$ | $(0,0),(0,0),(0,1),(1,1)$ |
| $c,d$ | $(0,0),(0,0),(0,0),(0,1)$ |

If $u$ additional tags match the selected zero bits, the common part in each cell is $h+ug$. The two arms add one on opposite parities. The table proves equality of multisets for every $u$, including projections where a cell is empty.

### The optimal three-step trees

There are $8r$ rows. In either arm a fixed batch $a,b,e$ yields two cells of size $r-1$, four of size $r$, and two of size $r+1$. In A take $a,e$ first and choose $c$ on agreement or $b$ otherwise. This produces eight cells of size $r$, attaining the convex lower bound by Jensen's inequality.

In B the only balanced first measurements are $a,e$. The other original counts of ones are $4r+2,2r+2,4r+2$ for $b,c,d$ respectively. Every tag bit is 1 on fewer than $4r$ rows by at least four. If the first measurement is unbalanced, one subtree with four leaves has at least $4r+2$ rows. Thus the sum of positive deviations above $r$ among all eight leaf sizes is at least two.

If the first test is balanced, consider either child. Only the other of $a,e$ can split its $4r$ rows evenly. The counts for $b,c,d$ are $2r+1,r+1,2r+1$. A tag bit has fewer than $2r$ positives. After $a,e$, each first-outcome subtree has a cell with $a\ne e$ where the counts for $b,c,d$ are $r+1,1,2r-1$. A tag bit has fewer than $r$ positives. No test can split this cell evenly. Hence each of the first-outcome subtrees has a nonuniform four-leaf profile totaling $4r$. Each contributes at least one positive deviation.

Pad early stops with empty leaves. The total deficit below $r$ equals the total excess $D$ above it. Each unit in the excess costs at least $F(r+1)-F(r)$ and each unit of deficit saves at most $F(r)-F(r-1)$. Thus every B tree costs at least $8F(r)+D\,D_F(r)$ with $D\ge2$. The displayed fixed batch attains that lower bound. As fixed profiles match, this establishes both fixed optima too.

### Transporting the result to any order

Apply the [parity construction](hierarchy.md) to $e$ with $k-2$ independent extra bits and their individual tests. Every proper subset of the shares is uniform independent of the seed. Taking all shares reveals $e$ and those bits by a bijection. Thus all profiles match, and all labeled laws through order $k$ match. The [convex-cost lift](information.md) multiplies both fixed and adaptive costs by $2^{k-2}$ without changing their per-row values. Its simulation stops after three charged seed probes. For a prefix with $s$ compatible seed rows and $j$ unread free bits, there are $s2^j$ lifted rows and at most $2^j$ remaining leaves. Convexity bounds the cost by $2^j F(s)$ from below. That prefix appears once on each of the $2^j$ compatible free-bit tapes. Taking the auxiliary tests first attains the bound. This proves the theorem.

### An exact criterion at the smallest width

At width $m=k+3$, a gap in an optimal convex cost at the stated horizon exists **exactly when** $D_F(2)>0$. After a depth-$k$ prefix the survivors have distinct three-bit suffixes. Every subset of the cube can be divided as evenly as possible on one coordinate, with just one possible exception in cardinality. A set of five must have a two-against-three split. Otherwise flip polarities so each column has at most one 1. There are at most three 1s, insufficient to distinguish five words. Six words omit two words differing on some coordinate, leaving a three-against-three split there. Sizes zero to three and seven or eight follow directly. The only remaining size is four, where the best nonconstant split gives either $F(1)+F(3)$ or $2F(2)$. If these agree, every prefix has a completion cost determined by the initial counts. Otherwise the $r=2$ witness suffices. At smaller widths [the two-bit suffix argument](minimum.md) rules out every such gap.
