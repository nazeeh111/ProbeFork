# What fixed diagnoses and individual deadlines leave out

Changing $d$ binary tests can [move the optimal certification rate](../../paper/halfgap.tex) by nearly $1-2^{-d}$ even when every fixed batch identifies exactly the same named rows. For a [second pair](../../paper/pooled.tex), fix **any initial batch** before seeing its outcomes. With optimal adaptation thereafter, the two menus agree on the single-device count at every remaining budget. With nine purchases shared between two devices, the optima differ at $390/576$ and $384/576$.

Both comparisons use distinct binary rows, a uniform hidden row, unit costs, a hard budget on every path and a reader that certifies only a uniquely determined row. The menus have the same response counts through order $k$ and the same multiset of positive cell sizes for every indexed subset. They may assign different readings to a particular name.

## The sharp gap and what the names preserve

For row $i$, an identifying set meets every set of coordinates on which $i$ differs from a rival. Its inclusion-minimal choices are precisely [Wróblewski's local reducts](https://www.jakubw.pl/com/bib/1998_RSCTC.pdf#page=1) with each full word as a decision label. [Rseslib computes these sets per object](https://github.com/awojna/Rseslib/blob/cc3dc25724b6c4f0947f9111ff2e68a6fc054791/src/main/java/rseslib/processing/reducts/AllLocalReductsProvider.java#L68-L83) from [discernibility sets](https://github.com/awojna/Rseslib/blob/cc3dc25724b6c4f0947f9111ff2e68a6fc054791/src/main/java/rseslib/processing/discernibility/DiscernibilityMatrixProvider.java#L174-L217). [Yao and Zhao, Definition 7](https://www2.cs.uregina.ca/~yyao/PAPERS/is_reduct_construction.pdf#page=11) compare matrices by their global reducts. [Zilles et al., Lemma 10](https://www.learningtheory.org/colt2008/papers/125-Zilles.pdf#page=7) study which minimum-size teaching sets survive removing an instance. Here the comparison retains all inclusion-minimal choices for every row on the same index set. It leaves open which rivals a test separates. In the 24-row example, 12 rows change their final bit, so the pairwise disagreement set changes for $12\cdot12=144$ unordered pairs.

There is also a close [precedent in the author's own work](https://github.com/nazeeh111/open-mathematics/blob/a29bbe54b9e6418bc311226dcde9b7f8ef0c8af2/problems/23-decision-tree-learning/conflict-hints.tex#L97-L126). For a uniform input, the bound on the probability of both predicting a Boolean label correctly and using only coordinates from locally minimal conflicts tends to one half. In that model removing any single coordinate from such a conflict ends it. Here both policies can use every test. We compare their unrestricted optima on two matched instruments. [CryoSelect](https://github.com/nazeeh111/CryoSelect/blob/5b718bf0a30d3aa3814c8190d9df8a426b0281d5/cryoselect/completion.py#L126-L139) also computes hindsight certificate costs with a complete transcript.

**The upper bound follows from a general value-of-information inequality.** Let $v_A,v_B$ be optimal success probabilities under any common prior. Write $\Delta(i)$ for the vector of bitwise differences between the two versions of the $d$ changed columns. Let $s$ be its support size and $p_*$ its largest atom. Then

$$
v_A\le s v_B,\qquad v_B\le s v_A,\qquad
|v_A-v_B|\le 1-p_*\le 1-2^{-d}.
$$

For each possible vector $c$, run A's tree on B, flipping the changed readings indicated by $c$ for planning. Keep the actual measurements for diagnosis. Stop if the planning history is impossible. Every A success on a row with $\Delta(i)=c$ is still a success by the named match. Sum over $c$ for the multiplicative bound or use the most likely $c$ for the additive bound. Exchange the arms for the reverse direction.

Equivalently, take B's policies as actions and their rowwise successes as gains. Knowing $\Delta$ gives a choice of policy attaining at least $v_A$. The factor $s$ is the deterministic-signal case of [Alvim et al., Theorem 5.1](https://homepages.dcc.ufmg.br/~msalvim/publications/2012-CSF.pdf#page=8). The substantive step is the [matching lower construction](../../paper/halfgap-proof.tex) approaching $1-2^{-d}$ for each fixed $d$. Its widths and budgets grow. The [small guard example](../../tools/onecolumn/named.json) checks matching and decoding and gives equal optima of 464 out of 576.

## The same count after any prescribed initial batch

Use the six tests numbered 0 through 5 in the [shared-deadline example](../../paper/pooled.tex). For a batch $J$ and answer $y$, let $C_T(J,y,r)$ count how many compatible rows can be certified optimally with $r$ further purchases. Set it to zero on impossible answers. Fix the whole batch before seeing any answers and then allow fully adaptive continuation. The optimal count is

$$
W_T(J,r)=\sum_y C_T(J,y,r).
$$

The two menus agree on $W$ in **all 256 comparisons** over the 64 batches and $0\le r\le6-|J|$. Larger budgets add nothing. They also agree on the separate $C$ curves at all 184 reachable assignments to subsets of ordinary tests 0 through 4.

The changed test exposes the distinction. For $J=\{5\}$ and four more purchases the counts are

| Menu | Answer 0, out of 11 | Answer 1, out of 13 | Total, out of 24 |
|---|---:|---:|---:|
| A | 9 | 13 | 22 |
| B | 11 | 11 | 22 |

A direct check distinguishes agreement on batches from agreement on policies. Open with 5. Buy 0 on answer zero and 4 on answer one, then optimize the last three purchases separately in each menu. This gives **22 in A and 20 in B**. Reversing the two choices gives **20 in A and 22 in B**. Buying 4 on both branches gives 22 in both.

The optimal counts for budgets 0 through 6 are $(0,0,1,5,12,22,24)$ in both menus. If one tree attained the entire curve, summing the numbers still unresolved at budgets 0 through 5 would give total depth 104. The minimum total depths are 113 and 114. Each deadline allows a different tree.

<details>
<summary>Reproduce the batch and branch comparisons from the repository root with Python</summary>

~~~python
from itertools import product
from probefork import Oracle, Table
from tools.poolcheck.finite import DESIGNS

n, cols = DESIGNS["pooled"]
models = [Oracle(Table(n, (*cols[:5], e))) for e in cols[5:]]

def curves(model, batch):
    tests = [c for j, c in enumerate(model.table.columns) if batch >> j & 1]
    answer = {}
    for bits in product((0, 1), repeat=len(tests)):
        live = model.table.full
        for c, b in zip(tests, bits):
            live &= c if b else ~c
        if live:
            answer[bits] = tuple(model.value(h, live).solved for h in range(7 - len(tests)))
    return answer

checks = histories = 0
for batch in range(64):
    a, b = (curves(m, batch) for m in models)
    totals = [tuple(map(sum, zip(*c.values()))) for c in (a, b)]
    assert totals[0] == totals[1]
    checks += len(totals[0])
    if batch < 32:
        assert a == b
        histories += len(a)
    if batch == 32:
        assert [tuple(c[(y,)][4] for y in (0, 1)) for c in (a, b)] == [(9, 13), (11, 11)]

def adaptive(model, choices):
    e = model.table.columns[5]
    cells = (model.table.full ^ e, e)
    return sum(model.q(4, live)[j].solved for live, j in zip(cells, choices))

assert [[adaptive(m, js) for m in models] for js in [(0, 4), (4, 0), (4, 4)]] == [
    [22, 20], [20, 22], [22, 22]
]
assert [-m.value(6).neg_cost for m in models] == [113, 114]
assert (checks, histories) == (256, 184)
print(checks, histories)
~~~

</details>

## How long can conditional agreement last?

Here is a consequence of the [parity construction](../../paper/theory.tex). For each seed test $j$ choose a nonnegative integer $q_j$ and replace the test by $q_j+1$ binary readings. Give each row $q_j$ extra independent fair bits and make the last reading the seed answer XOR all these bits. Use the same extra bits in both menus, independent across tests and devices. Only the masked endpoint of test 5 differs. Put $Q=\sum_j q_j$.

For any transcript let $t_j$ count readings of group $j$, let $S$ comprise the completely read groups, and let $y$ be their parities. Set $a=\sum_{j\notin S}(q_j-t_j)$. Each compatible seed row has exactly $2^a$ extensions. Its conditional probability relative to the other seed rows is unchanged by the partial groups. With $r$ purchases left the optimal **count of expanded rows** is

$$
\begin{cases}
0 & r<a,\\
2^a C_T(S,y,r-a) & r\ge a .
\end{cases}
$$

Indeed, success requires at least $q_j$ readings of every group to distinguish the additional bits. Simulate the first $q_j$ readings in request order by independent fair bits, using the actual seed query to answer the last. The physical readings can be requested in any order. Every successful path spends exactly $a$ of its remaining purchases on simulated readings. Truncating before a seed query beyond $r-a$ preserves every success. Conversely, pay for those $a$ readings first and run an optimal seed policy.

For a fixed batch each attainable seed answer $y$ occurs across $2^{Q-a}$ expanded responses, each with $2^a$ rows per compatible seed row. This preserves all indexed profiles, and the batch count is $2^Q W_T(S,r-a)$ when $r\ge a$. Named isolation requires $a=0$ and isolation of the seed row by $S$. For $n$ independent devices the same simulation translates both serial and unrestricted success probabilities by adding $nQ$ to the deadline. In the serial case buy the preliminary readings when starting each device.

* Expanding **only test 5** with $q_5=k-2$ and all other $q_j=0$ gives the paper's width $k+4$. Every transcript missing at least one share of test 5 has the same conditional optimum at every remaining budget, by the 184 ordinary assignments above. Up to length $k-2$, even forcing one more specified action gives equal counts. If it completes test 5 then all $k-2$ earlier readings were its shares, and the two branches sum to the seed's common forced count. Otherwise test 5 remains incomplete and the conditional optima still agree.
* Expanding **every test** with $q_j=q$ keeps every group incomplete during any history of length at most $q$, even with adaptively chosen indices. The observed bits are fair and the seed prior is intact. Thus the conditional counts agree at all remaining budgets, **even after prescribing any further fixed batch** before adapting. For that batch, sum the displayed formula over its answers. Each feasible seed answer has the same number of extensions because all initial groups were partial or untouched. Labeled laws agree through $3(q+1)-1$ readings since at most two seed groups can then be complete. This version uses $6(q+1)$ tests and $24\cdot2^{6q}$ rows. The pooled difference persists at the shifted deadlines.

## Where the shared-deadline claim starts

[Shaltiel, §§3 and 5](https://eccc.weizmann.ac.il/report/2001/009/download/#page=5) already separates reallocating queries from capping each instance. [Drucker, §8.1](https://arxiv.org/pdf/1005.0644#page=23) directly models search by observing a partial assignment extending a witness. Take the witnesses to be the labeled isolating patterns. In code, [CSLib's capped product theorem](https://github.com/cslib-community/cslib-frontier/blob/f94cbdcf742ad773666384ac98f30f0ee19763e7/CslibFrontier/Computability/QueryComplexity/DirectProduct.lean#L241-L254) and [two-copy counterexample](https://github.com/cslib-community/cslib-frontier/blob/f94cbdcf742ad773666384ac98f30f0ee19763e7/CslibFrontierTests/QueryComplexity/DirectProduct.lean#L117-L130) show why the cap matters. The counterexample gives credit for correct guesses.

The [deadline proof](../../paper/pooled-proof.tex) uses the product principle of [Ben-David and Blais, Lemma 5](https://arxiv.org/pdf/2512.08268#page=8). Their [§2.1](https://arxiv.org/pdf/2512.08268#page=12) specifies Boolean scores in $[1/2,1]$. ProbeFork directly proves the analogue for mandatory completion. For serial testing, the convex hull of attainable completion laws plays the role of the allowed conditional laws in [Lacker, §1.2, equations (1.8)–(1.9)](https://arxiv.org/pdf/1609.04744#page=6). This gives a large-deviations precedent for the serial exponent. In particular, the maximum log moment over that hull equals the maximum over individual trees.

Under interleaving, the number of tests spent on the first device to finish can have a distribution outside this hull. On two B devices, read test 5 on each. Finish an 11-row branch first if possible, using minimum-mean continuations. The expected number of purchases **on that first completed device alone** is

$$
1+\left(1-(13/24)^2\right)\frac{40}{11}+(13/24)^2\frac{50}{13}
=\frac{451}{96}<\frac{19}{4}.
$$

Every single-device tree requires at least $19/4$ purchases on average. Choosing which device to complete first changes the distribution. The other device's opening still counts against the shared deadline.

The benefit of resuming a task for expected reward appears in [Gupta et al., Appendix A.3](https://rakri.github.io/papers/GuptaKMR11.pdf#page=26). Switching variance according to progress appears in [Wagner, Shende and Altuğ, §I](https://arxiv.org/pdf/1908.11428#page=1). [Chen, Epstein and Zhang, Corollary A.3](https://arxiv.org/pdf/2106.05472#page=33) supplies the controlled-sum limit. Here even the best serial policy can use all earlier completions. The interleaved policy sees the costs of the fixed branches **before** choosing the variance on the remaining branches. The [specific finite menu](../../tools/poolcheck/finite.py) gives limiting all-device success of about 53.66% versus 52.18% at the critical deadline. Away from that deadline, the separation approaching one compares **two menus** and already holds under serial testing.

## Search scope

This supplements the [portfolio](own.md) and [mathematical](pressure.md) audits. The 20 December 2026 search used web and arXiv discovery, followed by checks of the linked papers and source revisions. Terms included *same teaching sets*, *equivalent discernibility matrices*, *gain functions*, *fair decision trees*, *discounted score*, *strategy-driven large deviations*, *Markovian bandit preemption* and *compound dispersion*. External code was inspected as source. The finite checks used ProbeFork inputs. No located result gave either full conjunction of constraints and conclusions. This is a bounded search and cannot establish priority.
