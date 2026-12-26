# Perfect assisted diagnosis can transfer almost no conclusive evidence

[Study protocol](../../experiments/unknown/PROTOCOL.md) · [Construction and checks](reader.py) · [Exact counts](reader.json)

Let $h\ge3$ be a measurement limit, with $N=2^h$ equiprobable specimen names. One of two equally likely instrument settings is drawn independently of the name. A controller knows both binary response tables and sees its own purchases and readings. All tests cost one. The setting can change the answer of just one test $e$. Define two scores of a tree $T$, both as probabilities over $2N$ equally likely worlds.

* $A(T)$ counts a success if an informed reader given the setting at the end could name the specimen uniquely.
* $S(T)$ counts a success if the transcript alone forces the same specimen in every compatible world.

Use $A^*,S^*$ for the separate optima and $S_A$ for the **best** specimen score among all assisted maximizers. The gap $S^*-S_A$ measures the loss that even the most favorable choice among those maximizers cannot avoid.

**Theorem.** If $A^*=1$, then
$$
 S^*-S_A\le 1-\frac4N .
$$
Equality is attainable at every budget $h\ge3$ by a [matched family](../../probefork/generate.py) with $2h$ tests. In this family $S^*=1-2/N$, whereas **every** assisted maximizer gives $S(T)=2/N$. Its full-information planner and the assisted planner limited to public measurements both achieve perfect identification. The ability of the final reader to interpret the changed test is essential.

For the stronger screen that the two $e$ columns differ in at least four names even after polarity reversal, a second family has $2h+1$ tests at budgets $h\ge4$. Its unavoidable loss is $1-6/N$. For a sharper result at this screen see [the sharp example](../screencheck/README.md). Both families here satisfy the shared base, pair-count, partition, multiplicity and control requirements. These are controlled constructions. They do not establish prevalence or the behavior of trained policies.

## The upper bound

Call a name aligned if it gives the same $e$ reading in both settings and reversed otherwise. Let $D$ count aligned names. We use two consequences of the $N=2^h$ assumption.

**Counting public successes in an assisted-perfect tree.** In such a tree every leaf has exactly one specimen from each setting. Indeed each setting requires $2^h$ distinct leaves and this saturates the binary tree. Every aligned specimen follows the same path in both settings and is therefore publicly identified. A reversed specimen is publicly identified precisely if its path skips $e$. At each node querying $e$ the names immediately before that test are the same in both settings. Both children receive equal numbers of names on the two settings since the tree is full. Thus the reversed names reaching this node split evenly by their setting-zero reading. Each reversed name reaching $e$ is counted at exactly one such node. The total is even. Consequently $NS(T)$ is even and at least $D$. If $D\ge3$, we have $S_A\ge4/N$ and the theorem follows.

**A nearly perfect public tree.** Suppose $0<S^*-S_A$ and $D\in\{1,2\}$. Therefore $S^*<1$, since public perfection implies assisted perfection. On a public optimum let $b$ be the number of failing nonempty leaves, $u$ the number of winning leaves holding just one world and $t=N-\text{number of nonempty leaves}$. Every other win holds two worlds, the two settings of the same name. The number of misses is
$$
 2N(1-S^*)=2(b+t)+u.
$$
If fewer than four worlds miss, then $b=1,t=0$ and $u\le1$. If $u=0$, the sole failing leaf would hold both copies of the last name, hence would be a success. Thus $u=1$. Its specimen $x$ has one successful copy and one in the failing leaf along with both copies of another name $y$. Only $x$ changes its path between settings.

The two paths of $x$ diverge at a query to $e$. The tree uses all $N$ leaves. The subtree beginning at this query has $2^k$ leaves for some $k\ge1$. Apart from the two leaves holding one and three worlds, each contains two. Thus $2^k$ names reach this query. All but $x$ must be aligned since only $x$ changes path. Hence $2^k\le D+1\le3$, so just $x,y$ reach the node. Some ordinary test must separate them. Otherwise the reversed $x$ and aligned $y$ would be identical on every test in one setting, contradicting $A^*=1$. Buying that unused test in place of $e$ gives public perfection, a contradiction. We conclude $S^*\le1-2/N$. The preceding parity argument also gives $S_A\ge2/N$, as required.

**Complementary settings.** When $D=0$, every specimen reverses its $e$ reading. Take an assisted-perfect tree. Whenever it calls for $e$, simulate answer zero without purchasing the test. Run its remaining ordinary tests. Each original leaf below that zero branch now contains just the two original names, since each specimen reaching $e$ would have answered zero on exactly one setting. If some unmeasured ordinary test separates the two names, use it. Otherwise only $e$ can distinguish them within a setting, so spend the saved purchase on $e$. The latter pair is publicly indistinguishable as names even after every purchase, since both give both $e$ answers across the settings. Paths skipping $e$ already succeed publicly. The modified controller is assisted-perfect and publicly identifies every name that could ever be identified without the setting. Hence $S_A=S^*$.

The argument is unaffected by private randomization. An average of probabilities equals one only if almost every contributing tree is perfect.

## What equality forces

Every subtree at a query to $e$ in an assisted-perfect tree receives an even number of names, since each setting fills a power of two leaves. Its reversed names are even in number by the preceding count, so its aligned names are even too. When $D=1$ every such subtree therefore has just reversed names. The same postponement argument applies separately to all these subtrees, giving $S_A=S^*$. When $D\ge3$ the bound is strict, since $S^*=1$ would imply $S_A=1$.

Thus equality forces $D=2$, $S^*=1-2/N$ and $S_A=2/N$. In **every** assisted-perfect tree all reversed names must reach a query to $e$, since otherwise a third name would win publicly. At most two reversed names can share their ordinary readings with any other name. Indeed, an ordinary tie between an aligned and a reversed name would preclude assisted perfection, and tied reversed names can never be resolved publicly. Every query to $e$ reached by reversed names alone can only contain such tied names. If an ordinarily unique reversed name reached this query, postponement within this subtree would improve the public score at no assisted loss.

Hence at least $N-4$ reversed names reach a query to $e$ together with aligned names. These queries must include both aligned names, so there can be only one. Its subtree holds at least $N-2>N/2$ names. This forces $e$ at the root and both changed columns balanced. All assisted-perfect trees attain the same minimum public score.

Finally the two aligned names cannot be ordinary twins. If they were, they would give opposite readings of $e$. Simulate the zero branch as in the complementary case. The one leaf containing the aligned zero name now receives both aligned names. A final purchase of $e$ separates them publicly. Every other leaf of the simulated branch consists of two reversed names and can again recover all ordinarily unique names by spending the saved purchase. This contradicts $S_A=2/N$. In particular, for families satisfying the [generator checks](../../probefork/generate.py), which require some tie before adding $e$, there is precisely one ordinary twin pair and both members are reversed.

## The attaining families

Put $L=2^{h-1}$, $v=L-1$, and write each name as $(x,p)$ with $0\le x<L$ and $p\in\{0,1\}$. The integer index is $2x+p$. Use these measurements.

* A block $a$ of $h-1$ tests reads the bits of $x$ except at $(0,1)$, where all its bits are one.
* Another block $b$ reads the bits of $x$ except at $(0,0)$, where all its bits are one.
* The ordinary test $q$ returns $p\oplus (x\bmod 2)$ at $x\notin\{0,v\}$ and zero otherwise.
* The special test has $e_0=p$ and $e_1=p\oplus 1_{\{x\ne0\}}$.
* The separate control substitutes the low bit of $x$ for $e$.

This has $D=2$. For the $D=4$ variant take $h\ge4$. Keep $e_1=p$ also at $x=1$, set $q=0$ at $x=2$, and add a test $r$ which is one precisely on $(2,0),(3,1)$.

The only equal ordinary responses are at the two names with $x=v$. The changed test separates them in each setting and the control preserves their tie. Every complete response class in either noncontrol setting is a singleton. Each ordinary bit in $a,b$ has $L+1$ ones, while $q$ has $L-2$ or $L-3$, respectively, and $r$ has two. The ordinary cuts are nonconstant and distinct up to reversal. The only balanced test in each instrument is $e$. The separate control is balanced too, so also distinct from all ordinary cuts.

Every ordinary test has the same intersections with $e_0$ and $e_1$. Within any reversed $x$ the two $p$ values give the same $a,b$. For $q$ the reversed $x$'s on which it varies consist of equally many even and odd indices, as removing $\{0,v\}$ or $\{0,1,2,v\}$ preserves parity balance. For $r$ the two positive names are reversed and have opposite $p$. Aligned names make no difference. These calculations also verify the multiplicity-stratified pair counts. At a reversed ordinary singleton the $e$ counts differ within its ordinary class, so a permutation inside the old classes cannot reconcile the settings. The minimum Hamming distance across the two choices of polarity is $D$.

## Exact optima and costs

**Assisted.** Buy $e$ first. On zero read $a$ and on one read $b$. In both settings the chosen block gives exactly $x$. The informed reader can then recover $p$ using the variation rule for $e$. The full binary tree argument forces any perfect policy to start with a balanced test, hence with $e$. Every path uses $h$ purchases. Each reversed name must go to different leaves in the two settings. Both leaves contain a specimen from the other setting with a different name. Only the $D$ aligned names survive a change to the public criterion.

**Specimen.** First buy $a$. At zero only $(0,0)$ survives. At $v$ buy one bit of $b$ to separate $(0,1)$ from the pair at $v$. Elsewhere buy $q$, except use $r$ at $x=2$ in the four-aligned variant. This identifies all except the pair at $v$, whose members are publicly indistinguishable even with all measurements. The score is $(N-2)/N$ at mean cost $h-1/N$.

This cost is minimal. At least $N-2$ successful leaves and one failure leaf are necessary. Each nonempty leaf at depth $d$ uses $2^{h-d}$ of the $N$ available depth-$h$ positions. An early stop must therefore be the only such stop, at depth $h-1$ with exactly $N-1$ nonempty leaves. In this case each success contains both copies of a specimen, and the sole failure contains four worlds. If this larger leaf were the early stop, every leaf would carry two worlds per position consumed. The root would have to split the worlds equally. The only such test is $e$, which separates the failure worlds and prevents that common leaf. Thus only a two-world success can stop early, saving at most two purchases in pooled cost.

## Where the learned objective would have to change

For a weight $0\le\lambda\le1$ on public proof, the exact optimum is
$$
 \max_T \left((1-\lambda)A(T)+\lambda S(T)\right)
 = \max\left\{1-\lambda\left(1-\frac{D}{N}\right),\,1-\frac{2}{N}\right\}.
$$
The threshold is $\lambda=2/(N-D)$. Below it every maximizing tree queries $e$ first and is assisted-perfect. Above it all maximizers are specimen-optimal and start elsewhere. At equality both displayed policies maximize the score, but minimum cost favors the public policy. These conclusions refer to exact global optima of this scalar objective. They say nothing about how reliably a neural optimizer finds them.

To see this, an ordinary first test is unbalanced on each setting. Its smaller branch has at most $L-1$ names, and its larger branch must put more than $L$ names in at most $L$ leaves. At least two fail in the latter branch. Consequently $S(T)\le A(T)\le1-2/N$ for every such tree. Both bounds are attained together by the displayed public policy.

For an $e$-first tree, any public success on a reversed name is a singleton leaf empty on the opposite setting. On each setting the number of empty leaves is at most the number of failures on that setting, by subtracting the number of occupied leaves from the bound $N$. Therefore
$$
 S(T)\le D/N+1-A(T).
$$
Since $S(T)\le A(T)$ as well, we have $S(T)\le(1+D/N)/2<1-2/N$ for these parameters. For $\lambda<1/2$ substitution of the first inequality gives
$$
 (1-\lambda)A(T)+\lambda S(T)
 \le (1-2\lambda)A(T)+\lambda(1+D/N)
 \le 1-\lambda(1-D/N).
$$
Equality forces $A(T)=1$. For $\lambda\ge1/2$ the objective is at most $(1+D/N)/2$, strictly below the ordinary strategy. This proves the threshold and the strict implications. As $\lambda$ crosses it the transferred specimen score jumps by $1-(D+2)/N$.
