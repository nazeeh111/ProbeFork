# A strict reversal when only the labels change

[Study](../../experiments/refinement/README.md) · [Protocol](../../experiments/refinement/PROTOCOL.md) · [Exact finite receipt](evidence.json) · [All larger multiplicities](tail.py)

Give each of two possible settings $d$ interchangeable labels. This copies every world equally often. The joint law of the specimen and its reading vector stays fixed. A public identity proof requires a single surviving specimen regardless of its labels.

On the simulated instrument **aperture-00298**, the shipped circuit-trained Plan score earns **26, 10, 10, 26** public wins out of 64 for $d=1,2,4,16$. Every smooth maximizer gives these counts. They persist with optional early submission. The response law, budget, weights and grading have not changed. In particular, there is a strict drop and recovery under the analytic objective before rounding or breaking ties.

These are two **post hoc** examples for the first Plan seed 26001. We looked at all 320 original test pairs. The first example is the unique largest loss between one and two copies at the recorded priorities. The second, **aperture-00020**, is the earliest of six largest losses subject to an additional screen. We required optimal public counts at both endpoints, the same pair of openings at one and sixteen copies, and a common opening on both middle runs different from either endpoint opening. We also required the middle counts to match. No inference about prevalence follows from selecting the examples.

## What the tree does

Each row below gives the maximizing first tests, indexed from zero, and the public wins across both arrangements of the same instrument. A has configurations X and Y, B has X and Z. Values count the original 32 worlds per arrangement. Each run spends three purchases on every trial. The table includes an exploratory sweep beyond the recorded four multiplicities.

| Copies $d$ | 00298 opening A | B | Wins | 00020 opening A | B | Wins |
| --- | --- | --- | ---: | --- | --- | ---: |
| 1 | 4 | 0 | 26 | 6 | 2 | 22 |
| 2–5 | 0 | 0 | 10 | 0 | 0 | 8 |
| 6 | 0 | 0 | 12 | 2 or 5 | 2 or 5 | 16 |
| 7 | 4 | 4 | 20 | 2 or 5 | 2 or 5 | 16 |
| 8–10 | 4 | 4 | 24 | 2 or 5 | 2 | 20 |
| 11 and above | 4 | 0 | 26 | 6 | 2 | 22 |

The table applies to integer $d$ and exact smooth scores. At the four study points, the smallest gap between the best and next opening on either arrangement is at least 0.259403 on 00298 and 0.096936 on 00020, measured in total smooth utility units. Even if the controller replans optimally for public success after the first purchase, the common opening at $d=2$ on 00298 reaches only 24 wins. The actual smooth decisions after opening lose a further 14. On the B side the four study points all start with test zero. Only the denser sweep reveals the change to test four for $7\le d\le10$.

### What is invariant

Write $s$ for the original number of worlds at a leaf and $n$ for the number of distinct names. With coefficients $(a,b,c)$, put $\eta=2b+c$. The score of a leaf is

$$
 3ds\tanh\left(4\eta+\frac{4(a-2bn)}{ds}\right).
$$

At every fixed $d$ the quantity inside the hyperbolic tangent is a strictly increasing affine transformation of its value at one copy. Thus **every per-world terminal ranking agrees**. The tree sums these transformed utilities with the leaf masses. The ordering of those sums can change. In 00298 A at one copy the optimal tree has seven $(2,1)$ leaves and one $(18,9)$ leaf, giving 14 wins. At two copies its replacement has five $(1,1)$ leaves and one each of $(4,2),(7,4),(16,8)$ in original units, giving only five wins.

### What changes with ties

The opening sets at all four study points consist of single tests. We enumerated the full set of 5,040 shared priorities per pair, carrying each priority throughout a run. On 00298 this gives two distinct pairs of deployed trees at one or sixteen copies, and three at two or four copies. On 00020 the numbers are 68 and two. Later choices can therefore depend on priority. Even allowing ties to resolve independently at every node, no optimal tree changes the tabulated win count.

## Reproduction

From the project root, with Python 3.11 or later, run

~~~sh
python -BS -m tools.labelwitness
python -BS -m tools.labelwitness.tail
~~~

No NumPy, PyTorch or simulator imports are needed. The [record reader](records.py) checks the portable weights against the three binary64 values in the archived checkpoint. It recomputes optical fields from signed integer sites, references and spatial frequencies, reconstructs the installed responses and checks the public forced-opening values. The [first command](./__main__.py) verifies the exact selected actions, terminal survivor masks, expenditure, head signs and public counts against the study files. Its `--print` option emits the receipt. Scores for all seven forced openings at the study points are enclosed by integer pairs in millionths. The counts of optimal trees refer to pruned trees with informative binary splits. Deleting a constant test cannot change any leaf total or improve the best score.

[Integer verification](bounds.py) takes the represented weights as exact rationals. To bound $\tanh(t/2)$ we enclose $\exp(|t|)$ in units of $10^{-30}$ by rounding each term outward through degree 96. After term 96 the omitted tail is at most term 97 divided by $1-|t|/98$. We check positivity of that denominator and transform the resulting interval using $(y-1)/(y+1)$ with the appropriate sign. Child scores add. An overlapping comparison is allowed only if both trees have the **same multiset** of $(s,n)$ leaves, which proves exact equality. The verifier propagates all maximizing choices and counts ties. It compares the exact and millionth-rounded maximizing sets at every reached or counterfactual state for $1\le d\le16$, both with and without early stopping. All agree.

## Why the recovery lasts in exact arithmetic

The second command proves stability for every real $d\ge11$ in the mathematical continuation of the score. For each arrangement enumerate all attainable leaf multisets, including early stops. There are 3,003 and 3,531 for 00298, and 5,780 and 6,335 for 00020. A single multiset can come from many different trees.

Let $x=1/d$, $B=4\eta$ and $u=4(a-2bn)/s$. After dividing the total by $3d$ the contribution of a leaf is $s\tanh(B+ux)$. For any real center, the Taylor coefficients $c_j$ of tanh have absolute value at most one. Indeed $c_0=\tanh(B)$, $c_1=1-c_0^2$, and from $y'=1-y^2$,

$$
 (j+1)c_{j+1}=-\sum_{i=0}^{j}c_i c_{j-i}\quad (j\ge1).
$$

Induction gives the bound, so Taylor's theorem bounds the absolute remainder after degree 12 by $|ux|^{13}$. The checker propagates integer enclosures for the coefficients using this recurrence.

Compare the winning multiset at $d=1$ with any distinct rival. Choose a common integer $M$ clearing all denominators of $u$ and put $z=x/M$. Let $A_j$ be the difference of the multisets' moments $\sum s(Mu)^j$. The constant term cancels. Let $r$ be the first nonzero moment index. Start $L_{13}$ at the negative **sum** of the absolute thirteenth moments of both multisets. For $j=12,\ldots,r$ compute outward-rounded lower bounds

$$
 L_j=\operatorname{lower}(c_j A_j)+\min\left(0,\frac{L_{j+1}}{11M}\right).
$$

As $0<z\le1/(11M)$, the difference of the normalized scores is at least $z^r L_r$. Every one of the 18,645 comparisons has $L_r>0$. Thus the winning leaf multiset is unchanged throughout this interval. The trees realizing it, their openings and their public counts are consequently unchanged as well.

### Precision boundary

This last statement concerns analytic smooth scores. A fixed rounding unit can eventually mask the shrinking gap. On 00298 A at $d=2^{23}$, test 4 remains uniquely optimal analytically. Rounding the exact action scores to millionths introduces a tie with tests 0 and 1. The rounded policy can then earn 10 to 14 public wins under arbitrary local tie choices. This is an arithmetic example on compressed counts. It does not require constructing millions of copies or assert a particular floating-point implementation behaves identically there.
