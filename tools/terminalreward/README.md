# How many purchases can expose a changed objective?

[One purchase](SHALLOW.md) · [Exact intermediate scores](KERNEL.md) · [Sign test](../leafproof/README.md) · [Smooth planning failure](../smoothgap/README.md) · [Executable constructions](./__main__.py)

The sign test asks whether the head puts every final cell on the correct side of zero. A planner **sums** leaf values. Different magnitudes on cells with the same verdict can change a decision. Here is a converse about the entire set of optimal trees, including trees tied on public success.

## Setting

Fix integers $k\ge1$ and $M\ge2$. Give each of $N$ names one copy in each of $M$ settings, all $MN$ worlds equally likely. Both the specimen name and the setting stay fixed. Binary responses are deterministic. At most one test $e$ depends on the setting. For every fixed batch of at most $k$ tests, the joint distribution of readings on a uniform name is identical in all settings. The public model includes the actual response tables with names aligned across settings.

Use this whole class of finite instruments. Width and population can vary. We allow coincident response words, even coincident settings, and impose no extra generator screens. A deterministic tree can stop at any time or buy another unpurchased test up to its budget. A leaf containing $s$ worlds and $n$ distinct names earns $s$ public wins if $n=1$ and zero otherwise. Count only nonempty leaves. Do not break ties by cost.

Let $F(s,n)$ be a single real function of the two counts, defined on $1\le n\le s\le Mn$. Score a tree by the sum of $F$ over its leaves. Call the score **equivalent** through a budget if its set of maximizing trees equals the set maximizing public wins, for every instrument above and every budget up to that bound. Equivalence includes every success tie. A failure can break a tie without selecting a strictly inferior experiment.

## Sharp depth theorem

For a **fixed** number of settings the smallest budget $H$ such that equivalence through $H$ forces equivalence at all budgets is

$$
 H=k+1\quad(M=2),\qquad H=k+2\quad(M\ge3).
$$

For the class with **up to** $M$ settings, requiring the very same function $F$ across smaller setting counts, the smallest depth is always $k+1$. In all cases the functions passing the full test are exactly

$$
 F(s,n)=\beta s+\alpha s\,{\bf1}\{n=1\},\qquad \alpha>0.
$$

The affine freedom per world is familiar from utility theory. The point is the exact depth needed to force it with deterministic, matched instruments and comparisons of the **optimal sets alone**. There are no lotteries over trees or rewards at intermediate states. Even at the stated depth the theorem quantifies over arbitrarily large libraries. It does not give a finite test of an arbitrary black box.

## Proof

The displayed form suffices, since total world mass is fixed. We prove necessity with small-depth witnesses. Two trees that both maximize public wins must tie on the surrogate. A tree below that maximum must score strictly less.

### Two ways to hide a change

If $h\le k$, a terminal history fixes the readings on a batch of at most $k$ tests. Every setting therefore contributes equally many worlds. The leaf mass is a multiple of the setting count. Add one to the public leaf value at $(s,n)=(1,1)$ only. This has no effect for at least two settings and doubles the whole score for one setting. The modified function is outside the claimed family.

Now fix $M\ge3$. Add $g(s\bmod M)$ to the public leaf value, where $g(1)=1$, $g(M-1)=-1$ and $g$ is zero otherwise. For $h=k+1$ the parent mass of any last split is a multiple of $M$. Its two child corrections cancel. At earlier stops the correction is zero. This preserves **all** tree totals, even with empty children, and is nonaffine. This obstruction depends on knowing a fixed setting count.

### Preserving the matching constraint

To hide arbitrary behavior of $e$, replicate a block of names under each of the $2^k$ binary tags of length $k$. Offer one ordinary test per tag bit. Retain all other ordinary readings and complement $e$ on odd-parity tags. With fewer than $k$ tag bits known, parity is fair even conditional on any ordinary readings from the block. Thus any batch of at most $k$ tests has the required law. A tree can buy the $k$ tag bits and examine one selected copy. All other branches can be kept identical in a comparison.

### Unsuccessful cells with two settings

Write $F(2n,n)=2\beta n$ for $n\ge2$. This form is forced. A single ordinary split dividing names into groups of sizes $p,q\ge2$ cannot earn any success, so it must tie with stopping. Consequently $G(n)=F(2n,n)$ is additive on integers at least two. The identity $G(2n)=2G(n)=nG(2)$ gives the result.

For $n\ge2$ and $n\le s\le2n$, let $r=s-n$ and $d=2n-s$. Take $r$ names permanently on each side of $e$ and $d$ names having one copy on either side. Apply the tag construction. Within one tag either answer to $e$ gives $(s,n)$. Even the complete words never identify a name. Buying $e$ after the tag must tie with stopping there. Its parent is a complete set of copies of $2r+d=s$ names, so $2F(s,n)=2\beta s$.

### Unsuccessful cells with a cap on the setting count

Suppose a common function is equivalent through $k+1$ on every number of settings up to $M$. Induct from two. For $m=3,\ldots,M$ the case $m-1$ fixes $F(s,n)=\beta s$ when $n\ge2$ and $s\le(m-1)n$. In an $m$-setting tagged block of $n$ names let $e$ separate one copy of every name from the rest. Both children obey the induction hypothesis and are unsuccessful even with all tests. Comparison with stopping forces $F(mn,n)=\beta mn$.

For the remaining cases let $d=mn-s$ with $1\le d<n$. Place one copy of each of $d$ names on the other side of $e$, leaving $(s,n)$ on the desired side. When $d\ge2$ the other side has $(d,d)$. When $d=1$ add a whole extra name on the other side, making it $(m+1,2)$ with $m+1\le 2(m-1)$. Both children are unsuccessful. The parent value is fixed by the previous paragraph and the other child by induction. This forces the desired value.

### Unsuccessful cells at a fixed $M\ge3$

Here the budget is $k+2$. Take two disjoint groups, each with a desired legal size $(s_i,n_i)$, $n_i\ge2$. In group $i$ assign $e=1$ to $s_i$ copies of $n_i$ names with at least one copy per name. Add two extra names permanently giving zero in each group. Include a binary group test and apply the tag construction. Every complete cell is unsuccessful. On the all-zero tag, after $e=1$, buying the group test must tie with stopping. Thus
$$
 F(s_1+s_2,n_1+n_2)=F(s_1,n_1)+F(s_2,n_2).
$$
Scaling by $2(M-1)$ gives
$$
 2(M-1)F(s,n)=(Mn-s)F(2,2)+(s-n)F(2M,2)
$$
by adding copies of the two boundary cells. Omit zero multiples. Hence $F(s,n)=As+Bn$ for $n\ge2$. Splitting one copy of every name from all others in a tagged block with at least two names and comparing to stopping forces $B=0$. Put $\beta=A$.

### One surviving name

On the class with a cap, or for two settings, a tagged construction with one name per tag forces
$F(m,1)=F(1,1)+F(m-1,1)$ for each permitted $m\ge2$. Reveal the tag. Optionally use $e$ to separate a single copy of that name. Both trees have perfect public success. Thus $F(s,1)=sF(1,1)$.

For **fixed** $M\ge3$ the same tag comparison gives $F(s,1)+F(M-s,1)=F(M,1)$. We need one more relation. Fix $1\le s\le M/2$. The following construction forces $2F(s,1)=F(2s,1)$ at depth $k+2$.

Use ordinary bits $A,B,C,D$ and test $e$. In the table, an active name gives $e=1$ in the indicated settings and zero elsewhere. Let $S$ be the first $s$ settings, $T$ the first $2s$.

| Name | $AB$ | $CD$ | Active settings |
| --- | --- | --- | --- |
| $p$ | 10 | 00 | $S$ |
| $q$ | 01 | 00 | $S$ |
| $u$ | 00 | 00 | outside $S$ |
| $v$ | 11 | 00 | outside $S$ |
| $w$ | 00 | 11 | $T$ |
| $x$ | 00 | 00 | $T$ |
| $y$ | 00 | 10 | outside $T$ |
| $z$ | 00 | 01 | outside $T$ |

For each distinct ordinary word in the table add two extra names always giving zero. At each word other than the three target words of $p,q,w$, also add two names always giving one. Thus only the active copies of the three targets can ever win. The total number of positives for $e$ and its intersections with each ordinary bit are constant across settings. In the top half the active pair always sums to $(1,1,0,0)$, and in the bottom half it sums to $(0,0,1,1)$.

Use **$k-1$** tag bits with the same parity rule, allowing an empty tag. Any batch containing $e$ and missing a tag has fair parity. A batch containing $e$ and all tags has no room for another reading. The constant intersections actually ensure matching through order $k+1$ in this construction.

Any success requires $e$ by the zero copies at the target word. It needs every tag bit since toggling a missing tag gives a different name among those zero copies with the same installed reading. In addition $p,q$ require both $A,B$ by their one-bit neighbors $00,00$ and $11,00$. Likewise $w$ requires both $C,D$ by its neighbors $00,10$ and $00,01$. These requirements are sufficient. At any fixed tag all potential winners have the same answers on the tags and $e$. They must therefore see the same first choice among $A,B,C,D$. Just two such purchases fit. A strategy can win either the $s+s$ copies of $p,q$ or the $2s$ copies of $w$, with no way to exceed $2s$. Both choices attain the optimum on every tag. The unsuccessful leaves contribute the same total since they have equal combined mass. Equality of the two remaining totals forces the doubling relation.

Define $D(s)=F(s,1)-sF(M,1)/M$ with $D(0)=D(M)=0$. Complementation gives $D(M-s)=-D(s)$. Doubling on the lower half and complementation on the upper give $D(2s\bmod M)=2D(s)$ everywhere. Iteration is bounded on the finite residues, forcing $D(s)=0$.

Finally early submission in the one-name-per-tag construction fails everywhere, while reading the tag wins everywhere. Strict preference forces $F(1,1)>\beta$. This gives $\alpha=F(1,1)-\beta>0$ and completes the proof.

## Scope

The lower witnesses preserve even the values of all tested trees for a fixed count of at least two settings. The converse concerns exact optimal sets before cost tie breaking. It does not prohibit an informative proxy that selects a strict subset of the best policies. The separate [smooth counterexample](../smoothgap/README.md) shows a strict loss for a particular proxy. Neither result says that every learning algorithm sees all of these constructions.

## Reproduce

~~~sh
python -BS -m tools.terminalreward
~~~

The standard-library check constructs matching instruments for $k=1,2,3$ and two through nine settings. It compares 4,556 batch histograms involving the changed measurement. The remaining histograms coincide by construction. It checks 75 symmetric splits, 216 complement splits, 315 deficit cases, 231 additivity cases and both families of 57 successful-cell comparisons. The decision recursion examines 52,322 states, including early submission, and checks agreement with the package oracle. See [the receipt](cases.json). The finite cases exercise the proof. The argument establishes the result for arbitrary sizes.

For the intermediate budget $k+1$ with a fixed number of settings, the [stronger classification](KERNEL.md) shows that an odd function of leaf mass modulo the setting count is the only additional freedom. The direct depth proof above gives a second route that avoids this classification.
