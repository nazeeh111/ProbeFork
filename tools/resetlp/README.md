# Exact adaptivity ratios for a reset sensor

For every budget $b\ge3$, a linear program with $b-2$ variables gives the **largest possible ratio of adaptive to fixed certificate probability**. The maximum is attained by a finite uniform population. The construction also admits a single adaptive policy optimal for both certification and guessing.

[Checked primal and dual witnesses](certificates.json) · [Independent verifier](__main__.py) · [Rational solver](solve.py) · [Population replay](replay.py) · [Reset model and optimizers](../resetcheck/README.md)

## Reproduce

From the repository root with Python 3.11 or newer, run

~~~sh
python -BS -m tools.resetlp
python -BS -m tools.resetlp.solve | diff - tools/resetlp/certificates.json
python -BS -m tools.resetlp.replay
~~~

The first command checks the stored optima for budgets 3 through 12. It rebuilds every affordable plan by counting actual nodes in binary trees. It counts switched strings and tuples of paths directly. Each record gives the nonnegative primal increments and a sparse list of dual weights with their $(d,r_d)$ pairs. The verifier checks primal feasibility, dual coverage of every objective coefficient and equality of the two objectives. The second command regenerates the records by exact simplex pivots. Neither command needs an external solver.

The third command expands the small constructions to individual, equally likely names. It runs the [reset optimizers](../resetcheck/solver.py) on the resulting response words. For budgets 3 and 4 it also compiles both arrangements to circuits and applies [the matched-family checks](../../probefork/generate.py). The five-purchase enumeration takes longer. The names and widths below are sufficient for this construction. No minimality is claimed.

| Purchases | Names | Ordinary tests | Adaptive proof | Fixed proof | Best guess accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 28 | 4 | 1/7 | 1/7 | 5/7 |
| 4 | 120 | 7 | 7/30 | 1/10 | 17/20 |
| 5 | 1,992 | 14 | 65/249 | 14/249 | 153/166 |

## Larger budgets

The [second file](extended.json) holds certificates for budgets 13 through 20, then 24, 32, 48, 64, 96 and 128. The [independent checker](../packcheck/README.md) verifies all affordable fixed lists at each supplied budget using a recurrence on depth and cost. It accepts the small certificates too. The [solver](separate.py) starts with one best inequality per depth. It finds violated constraints with integer arithmetic, adds those rows, and restores feasibility with rational dual simplex pivots. The [proof](../../article/reset-proof.tex) gives an equivalent linear program with quadratically many variables and cubically many inequalities in the budget. We have no polynomial bound on the number of pivots used here.

~~~sh
python -BS -m tools.packcheck tools/resetlp/certificates.json
python -BS -m tools.packcheck tools/resetlp/extended.json
python -BS -m tools.resetlp.separate 13 14 15 16 17 18 19 20 24 32 48 64 96 128 | diff - tools/resetlp/extended.json
~~~

The two solvers agree on the optima through twelve. The [compact construction](../compactreset/README.md) gives bounds on the number of sensors and specimens needed to realize optimal and nearly optimal ratios. The budget-128 certificate verifies an extremal probability ratio. It does not represent a simulated population of that size.

## Experiment

Choose arrangement A or B with equal probability. Retain one uniform name throughout. A deterministic binary test can be bought once. Each purchase of the additional sensor $e$ independently selects one of two settings with equal probability. Given an arrangement and name, the sensor is either constant or produces independent fair bits. Call the latter pairs **mixed**. In the frozen control, one setting persists and the complete word has the same distribution on A and B. A certificate requires zero likelihood on the rival arrangement. Write $A_b$ and $F_b$ for the largest certificate probabilities with adaptive purchases and a list fixed in advance. We consider $F_b>0$ and allow finite populations and menus of arbitrary size.

A **switch** means that both sensor outputs have occurred. Its probability on a mixed pair after $t$ readings is $f(t)=1-2^{1-t}$ for $t\ge2$ and zero otherwise. Before a switch every possible transcript has a rival explanation. Indeed a consistent frozen word has positive probability on both arrangements, and repeating the corresponding sensor answer has positive probability under fresh settings. After a switch the possible pairs are exactly the mixed pairs agreeing with the ordinary answers.

Let $V_d$ be the largest *prior mass* of mixed pairs that a depth-at-most-$d$ ordinary decision tree can certify after a switch. The prior includes the arrangement draw. Put $D=b-2$. Then

$$
 A_b=\sum_{d=0}^D 2^{1+d-b}V_d.
$$

To see the upper bound, fix an independent tape of fair sensor answers for the mixed pairs, including unused answers. On a tape with first switch at reading $t$, any successful branch spends at most $b-t$ purchases on ordinary tests in total. Simulate all sensor answers for free and truncate branches that would exceed this ordinary budget. No success is lost. The resulting ordinary tree certifies mass at most $V_{b-t}$. The first switch occurs at $t$ with probability $2^{1-t}$. Conversely, sample $e$ until the first switch or exhaustion and then run the optimal tree for the remaining budget.

If $V_0>0$, all mixed pairs are on one side and sampling only $e$ is optimal for both designs. This gives ratio one. For the other cases take $V_0=0$.

## The linear program

Write $n_d=2^{d-1}$ for the number of sibling pairs at the bottom of a full depth-$d$ tree. For $1\le r\le n_d$ set

$$
 c_d(r)=\sum_{k=0}^{d-1}\left\lceil\frac r{2^k}\right\rceil
 =d+2(r-1)-\operatorname{popcount}(r-1),
 \qquad c_d(0)=0.
$$

This is the minimum number of internal nodes in the union of $r$ paths from the root through distinct terminal parents. At distance $k$ above those parents a node covers at most $2^k$ of them. Taking the first $r$ parents from the left attains every bound at once. The second expression follows by summing $1+\lfloor(r-1)/2^k\rfloor$ digit by digit.

A plan $r=(r_1,\ldots,r_D)$ has integer entries $0\le r_d\le n_d$ and total ordinary cost $C(r)=\sum_d c_d(r_d)\le D$. Define

$$
 a_{ri}= f(b-C(r))
 \left[1-\prod_{d=i}^D(1-r_d/n_d)\right].
$$

The exact maximum of $A_b/F_b$ is

$$
 \boxed{\quad
 \max_{y\ge0}\sum_{i=1}^D f(b-i)y_i
 \quad\text{subject to}\quad
 \sum_{i=1}^D a_{ri}y_i\le1\quad\text{for every plan }r.
 \quad}
$$

It is a bounded rational program. The plan taking one path at depth $D$ bounds $\sum_i y_i$ by $2n_D$. Taking $y_D=2n_D$ with all other increments zero is feasible and gives ratio $n_D\ge1$, covering the case $V_0>0$.

### Upper bound

Set $y_i=(V_i-V_{i-1})/F_b$. The increments are nonnegative. Summing the first-switch formula by increments gives the displayed objective. For each depth $d$ choose an optimal tree and let $S_d$ be its set of certified mixed pairs, of mass $V_d$. Complete any short branches with dummy nodes that cost no real purchases.

For a given plan, independently at each depth choose the leftmost $r_d$ terminal parents followed by a uniform random tree symmetry. Buy the union of the ordinary tests on their paths, plus $b-C(r)$ readings of $e$. Duplicate or dummy nodes can only save cost. Every fixed mixed pair in $S_d$ has probability $p_d=r_d/n_d$ of having its path selected. Selection events for that pair are independent across depths. Having its path selected at even one such depth suffices after a switch.

For the expected covered mass, equivalently mark each depth independently with probability $p_d$ and take the mass of the union of the marked $S_d$. This equality concerns the expectation, by matching inclusion probabilities for each pair. The sets themselves need not be nested. Their union has mass at least the largest marked $V_d$ (zero when empty). Its expectation is at least

$$
 \sum_i (V_i-V_{i-1})\left[1-\prod_{d\ge i}(1-p_d)\right].
$$

Multiplication by the switch probability and division by $F_b$ give the plan constraint, since no randomized list can beat the best fixed list. This argument also allows shared physical tests across the trees.

### Matching construction

Take a rational optimal $y$. Use a separate full binary tree for every depth $d$ with $\sum_{i\le d}y_i>0$, assigning a distinct ordinary bit to every internal node. A path specifies the $d-1$ branch answers leading to a terminal parent and a final **one** at that parent. A path word has precisely these answers at the purchased nodes and zeros elsewhere.

* Type $i$ targets have total mixed prior mass $\lambda y_i$, with one common scale $\lambda>0$. For every $d\ge i$ independently choose a uniform path and install its word in tree $d$. Put zeros in earlier trees. Include all such tuples with multiplicities proportional to $y_i/\prod_{d\ge i}n_d$. A common denominator makes these multiplicities integral.
* For each target, create blockers by flipping **one required bit in each active tree simultaneously**, using every combination of such flips. Keep other bits fixed. Duplicate blockers can be merged. Each blocker is mixed on both arrangements. Every target is mixed on B only. The setting and matching details below implement these laws.

In a blocker no tree has a successful path. In each active tree either its only terminal one was erased or the address leading to it was changed. Thus after a switch, observing a target's entire path in any active tree rules out all blockers and proves B. If no such path was bought, select one unobserved required bit in each active tree. The corresponding blocker agrees everywhere observed, so no proof is possible. Blockers themselves cannot yield proof.

A fixed subset completing $r_d$ paths per depth costs at least $C(r)$ because these trees have disjoint tests. Among type $i$ targets its exact covered fraction is $1-\prod_{d\ge i}(1-r_d/n_d)$ by independent uniform paths. Hence $F_b\le\lambda$ by the constraints. Also $F_b>0$ since some target path is affordable. After a first switch with $d$ purchases left, traversing tree $d$ succeeds for all types $i\le d$. A missing tree can be skipped. Thus $A_b\ge\lambda\sum_i f(b-i)y_i$. The upper bound proves equality of the optimal ratio and forces both estimates to be tight. No assumption about the optimality of an individual constructed tree is needed.

### Matched settings and guessing

Here is a realization with a common first setting $X$ and second settings $Y$ on A and $Z$ on B. Use two extra ordinary bits $u,v$ in all four combinations at equal multiplicity for each word. Add a neutral indicator, one only on a new neutral word whose tree bits are zero. Replicate this word over $u,v$ as well. The comparison column $u\mathbin{\oplus}v$ is outside the offered menu.

| Word | Names per copy | $X$ | $Y$ | $Z$ |
| --- | ---: | --- | --- | --- |
| Target | $j=0,1$ | $j$ | $j$ | $1-j$ |
| Blocker | one | $u\oplus v$ | $1-X$ | $1-X$ |
| Neutral | $j=0,1$ | $j$ | $j$ | $j$ |

The full frozen law agrees across arrangements even conditional on the chosen setting. Every missed target still has a blocker with the same auxiliary bits. The neutral indicator separates the neutral pair from possible all-zero blockers. The neutral names never switch. If the integer multiplicity scale above is $L$ and the population has $N$ names, then $\lambda=4L/N$.

All three setting columns split the same ordinary cells into the same parts, up to relabeling. The comparison column splits none. On target and neutral cells each setting is balanced. On blocker cells the parity and its complement balance both overall and against each single ordinary bit when summed over the four tags. This cancellation holds separately at each refined class size, since the tags have equal multiplicities. The blockers supply ordinary cells with different within-cell counts for $X$ versus either second setting. The neutral pair prevents any second setting being the complement of $X$.

For completeness, no offered tree bit is constant or redundant up to complementation. In a given tree choose a target path through that bit. A blocker flipping the bit agrees with that target on all other bits of this tree. Across different trees the independent paths of the earliest positive type separate the columns, since every depth of at least two gives both answers at every node across those targets. The tag columns and their parity vary independently of the tree and neutral bits. The neutral indicator is constant on all targets and blockers. Each sensor column splits a target cell, distinguishing it from all the ordinary and comparison columns.

Let $s$ be the fraction of names that are targets. Even revealing all ordinary bits and $b$ sensor answers gives total variation only $s f(b)$. Blockers and neutral names contribute equally on both sides. Conditional on each target word, A produces a balanced choice of two constant strings while B produces a uniform binary string. The sign of the likelihood difference is the same across all target words for a given sensor string. The event of a switch alone therefore achieves the full variation. A fixed list using only $e$ and the adaptive certification policy above both detect this event exactly. Both attain optimal guess accuracy $(1+s f(b))/2$. This does not assert that the fixed list maximizing proof also maximizes guessing.

## Why plans can need several depths

At $b=7$, optimizing each depth in isolation would allow $V_1/F_b=32/31$ and $V_3/F_b=8/3$. The plan with one path at each of depths 1 and 3 costs four ordinary tests. With three sensor readings its constraint would have left side

$$
 \frac34\left(\frac34\frac{32}{31}+\frac14\frac83\right)=\frac{67}{62}>1.
$$

The joint optimum instead has increments $(8/9,16/63,32/21,16/3,24)$ and ratio $4645/252$. A dual certificate places weights $1/18,1/14,11/36,2,16$ on that two-depth plan and on the single-depth choices $(d,r_d)=(2,2),(3,2),(4,2),(5,1)$ respectively. Those weights cover each objective coefficient exactly.
