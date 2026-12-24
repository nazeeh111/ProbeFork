# A sharp instrument width for every convex posterior cost

Two menus have distinct binary response words, a uniform prior, and the same labeled joint counts on every set of up to $k$ tests. They also have the same multiset of positive cell sizes on **each** indexed subset, even the full menu. Only one test may change. The budget is $k+1$, with $k\ge2$. For a discretely convex function $F$ with $F(0)=0$, minimize $\sum_\ell F(s_\ell)/N$ over decision trees, where $s_\ell$ is the number of rows at leaf $\ell$. Write $D_F(r)=F(r-1)+F(r+1)-2F(r)$. See [the basic construction](convex.md) for examples and the statement without a width limit.

## Exact threshold

At width $m\ge k+1$, put $L=2^{m-k-1}$. The optimal adaptive losses can differ **if and only if** $D_F(r)>0$ at some integer

$$
2\le r\le L-2.
$$

Equivalently, let $r_*$ be the first index at least two with strictly positive second difference. The minimum number of tests is $k+1+\lceil\log_2(r_*+2)\rceil$. If no such index exists, the optimum is determined at all widths. Menus of width below the budget can simply be read in full.

All witnesses use $2^{k+1}r$ distinct words. In each, either version of the added test makes the old partition strictly finer. The more effective arm A has uniform leaf size $r$ under an optimal adaptive tree. The other arm B has no adaptive gain over its optimal batch. Its optimal loss, also the common fixed optimum, exceeds A's by $D_F(r)/(4r)$.

| Optimal decoder or cost | Width needed for a difference |
| --- | --- |
| One guess | No width suffices |
| Two guesses, entropy or expected number remaining | $k+3$ |
| Any list length from three through six | $k+4$ |
| Any list length from seven through fourteen | $k+5$ |

This result is about convex **total cell costs**. The rule rewarding singleton proofs is a different objective, with its own [sharp width](minimum.md).

## Why two curvature indices are invisible

At any common depth-$k$ prefix, a leaf of size $s$ consists of distinct suffixes from a cube with $2L$ words. Each final child has size at most $L$. A final action can simultaneously maximize the number of nonempty children and minimize the number with size exactly $L$.

* At $s\le L$, split any two surviving words if possible. No full child results when $L\ge2$.
* At $L<s\le 2L-2$, split any two absent words. Neither child is empty and neither is full.
* For $s=2L-1$ or $2L$, every available test gives the same unordered sizes.

The case $L=1$ reads the full menu. If $D_F(r)=0$ at all interior indices $2,\ldots,L-2$, then $F$ is affine on $1,\ldots,L-1$. Extend this line to $0$ and $L$. By convexity the two endpoint corrections are nonnegative. At $L=2$ take a supporting line at 1. Thus the best split cost depends only on $s$. The labeled counts control every prefix cell size, proving equality even if a first test is forced. This direction needs no profile matching. Early stops do not help since splitting cannot increase the sum for convex $F$ with $F(0)=0$.

## Packing the witnesses

First use $k=2$ and width $5+d$. Write the capacity as $L=4\cdot 2^d$. A tag $z$ is a $d$-bit vector. At each tag the available words have five other coordinates $a,b,c,d',e$. We write $d'$ for the fourth test to distinguish it from the tag length. Where convenient, move $e$ to the last position. Tags do not count as measurements unless their bits are purchased.

Start with [the sixteen words of the information pair](information.md) at the zero tag. For $r=2,3,4$ use these three initial designs.

* **Two.** Keep just the original sixteen.
* **Three.** Put the eight [extension words](convex.md#an-eight-row-extension-of-the-seed) at the all-ones tag.
* **Four.** For every one of the eight triples $(a,b,e)$ add $(c,d')=(0,0)$ at the all-ones tag and $(c,d')=(1,1)$ at the tag with all bits equal to $b$.

A nonzero tag is needed only when $d\ge1$. The new words are distinct and common to both menus. For $r=r_0+4w$ with $r_0\in\{2,3,4\}$, add $w$ full unused tags, each containing all 32 words. There are enough tags since $r\le L-2$. For $r\equiv 1\bmod 4$, take the complement of the construction for $L-r$ in the entire $(5+d)$-cube. This last case has $L-r\equiv3\bmod 4$.

### All batch profiles

In the initial designs only the four words of the parity switch on $(a,b,e)$ change, with zero tags and $c=d'=0$. Projections omitting one of these three coordinates agree with labels. For two and three the profile argument is given in [the basic proof](convex.md). In the four design, for a projection using all three coordinates only the cells with selected tag bits, $c$ and $d'$ zero can change, with unselected bits unrestricted.

* If no tag is selected, either kind of new row contributes the same amount at every triple when it passes the selected $c,d'$ conditions.
* If a tag bit is selected, the all-ones tag is excluded. A new row can contribute only when neither $c$ nor $d'$ is selected and $b=0$. At precisely those four triples the smaller of the two original counts is one, twice on each parity. The multiset of these counts after the common addition therefore still agrees on the two parities.

All full tags add constants within each projected tag pattern. A complement replaces every count $x$ on subset $J$ by $2^{5+d-|J|}-x$, including zero counts. Both operations preserve the matching conditions. In particular the old projection, omitting $e$, agrees with labels. Align the rows by that projection. Every initial design retains an old tie. In the complement case at least 24 words remain on the all-ones tag, which has only sixteen possible old responses. All upgraded words are distinct.

### An obstruction to eight equal cells

In each initial design A, query $a,e$, then $c$ on agreement and $b$ otherwise. This produces eight equal cells. The fixed batch $a,b,e$ in either arm has two cells of size $r_0-1$, four of $r_0$ and two of $r_0+1$. The following counts in B check the obstruction. Each tuple lists numbers of ones in columns $b,c,d'$ and one tag bit.

| $r_0$ | At the root | Given either answer on $a$ or $e$ | Given $a,e$ with $a\ne e$ |
| ---: | --- | --- | --- |
| 2 | $(10,6,10,0)$ | $(5,3,5,0)$ | $(3,1,3,0)$ |
| 3 | $(14,8,14,8)$ | $(7,4,7,4)$ | $(4,1,5,2)$ |
| 4 | $(18,14,18,12)$ | $(9,7,9,6)$ | $(5,3,5,3)$ |

The counts on $a,e$ and their joint cells are balanced. Adding a full tag adds exactly half the number of new words to each count on an original coordinate. A tag count increases by zero or by the entire number of new words. The differences of the last entries from the balanced counts $4r_0,2r_0,r_0$ are respectively $(-8,-4,-2)$ for two and $(-4,-2,-1)$ for both three and four. Each full tag changes these differences by $\pm(16,8,4)$, so none can vanish.

In B every first test except $a,e$ has a side containing at least $4r+2$ rows. After either balanced first test, the only balanced second test is the other one. Then in either first branch a cell with $a\ne e$ cannot be split evenly. Thus every eight-leaf B tree has total positive deviation from $r$ of at least two. Any shorter path can be padded to depth three by unused tests. A complement negates every leaf deviation of a complete tree relative to its new center, because each leaf is a three-test cylinder of capacity $L$. The sum of positive deviations equals the sum of negative magnitudes. Consequently the same bound holds on the complement, with the same attaining fixed batch and balanced adaptive A tree.

By [the discrete convex bound](convex.md#the-optimal-three-step-trees), the cost gap is exactly $D_F(r)/(4r)$. Finally the [parity lift](information.md) adds $k-2$ tests, increases the budget by $k-2$ and preserves the losses. This proves the claimed threshold.

## Reproduce

~~~sh
python -m tools.check_frontier
python -m probefork construct frontier --order 3 --cell-size 6 > frontier.json
python -m probefork objectives frontier.json --budget 4 --guesses 6 --arm left
python -m probefork objectives frontier.json --budget 4 --guesses 6 --arm right
~~~

The [generator](../probefork/realize.py) packs the minimum-width witness. Directly calling `packed_seed(r, bits)` also allows more width, in which case some extra tag tests can be redundant. The [checker](../tools/check_frontier.py) compares labeled and unlabeled profiles by direct projection, solves both adaptive and fixed problems and exhausts small final suffix sets. The [basic proof](convex.md) gives a simpler, often wider construction with identical gap magnitude.
