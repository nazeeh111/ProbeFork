# Which mechanism can the experiments distinguish?

A change in equipment has two effects in a diagnosis benchmark. It makes a new action available. It can also change which explanations count as equivalent. A success rate that counts both exact answers and complete ambiguity certificates mixes these effects. The sections below derive checks that separate them and map the prior work most likely to change their interpretation.

## Scope of the audit

The search through 19 December 2026 covered classical diagnosis, sequential decision trees, active learning, causal interventions, active feature acquisition and adaptive design. Queries combined *equivalence class determination*, *diagnostic resolution*, *observation point insertion*, *fault dictionary*, *optimal nonmyopic value of information*, *sequential hypothesis testing*, *verification versus search*, *active feature acquisition*, *pairwise synergy*, *k-wise marginals*, *parity*, *delayed feature value* and *adaptivity gap*. The search used publisher proceedings, author manuscripts, arXiv and GitHub. Code links below pin the inspected commits. This is a targeted audit. Recent preprints are identified as such. The absence of a matching theorem in these searches does not establish priority.

## Overlap with prior results

| Prior work | What it establishes | Consequence for interpretation |
|---|---|---|
| [Hyafil & Rivest, 1976](https://people.csail.mit.edu/rivest/pubs/HR76.pdf) | Constructing an optimal binary tree for expected identification cost is NP-complete in their formulation. | Finite exhaustive optimization has long-standing antecedents. Their complexity result concerns a particular decision problem. |
| [Goldman & Kearns, 1995](https://doi.org/10.1006/jcss.1995.1003) | A teacher who knows the concept can select examples that isolate it. | A smallest per-world witness gives a lower bound. An agent has to discover which witness to collect. |
| [Krause & Guestrin, 2005](https://www.ijcai.org/Proceedings/05/Papers/1154.pdf) | Distinguishes open-loop observation sets from contingent plans subject to pathwise budgets, with exact algorithms on chains. | Neither conditional planning nor Bellman recursion is a novelty claim. Compare adaptive and fixed plans with the same budget. |
| [Nowak, 2011](https://arxiv.org/abs/0910.4397) | Generalized binary search queries the disagreement structure of the surviving hypotheses. | Balanced splitting is a serious baseline. Its assumptions affect its guarantees. |
| [Golovin, Krause & Ray, 2010, §§3–4](https://papers.nips.cc/paper_files/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf) | Equivalence class determination (ECD) stops when the version space is contained in one target class. EC² greedily cuts weighted cross-class edges. The paper treats residual uncertainty even after all tests. | The central stopping condition is classical. A hard path budget with a reward for successful certification has a different objective from minimum expected cost to eventual success. |
| [Javdani et al., 2014](https://proceedings.mlr.press/v33/javdani14.html) | Decision region determination permits several overlapping sets of hypotheses for which the same decision is acceptable. | Unique full response classes are a special case. Any expansion to overlapping acceptable answers should account for this prior art. |
| [Cicalese, Laber & Saettler, 2014](https://proceedings.mlr.press/v32/cicalese14.html) | Diagnosis trees with guarantees on both worst and expected identification cost. | A mean expenditure does not certify a worst-case budget. |
| [Gan, Jia & Li, 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/27e9661e033a73a6ad8cefcde965c54d-Abstract.html) | Active sequential hypothesis testing with stochastic test outcomes and a required accuracy. | Noiseless row equality gives exact certificates only under the stated finite deterministic model. |
| [Ghuge, Gupta & Nagarajan, 2021](https://proceedings.mlr.press/v139/ghuge21a.html) | Measures how many adaptive rounds are needed to approximate stochastic submodular cover. | The first-or-never comparison below restricts the timing of a single experiment. All other tests can remain adaptive. |
| [Van der Linden, De Weerdt & Demirović, 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/1d5fce9627e15c84db572a66e029b1fc-Paper-Conference.pdf) | General dynamic programming for separable tree objectives and constraints, including cost-sensitive classification. | A custom exact solver for a small finite benchmark should be judged on objective fidelity, reproducibility and independent verification. |

### Diagnosis and changes of instrument

* [Veneris et al., 2005](https://www.eecg.utoronto.ca/~veneris/jetta4.pdf) prove functional fault equivalence or return a distinguishing input. Their definition quantifies over all allowed input vectors at the observed outputs. An enumerated subset of tests proves a claim only about that menu.
* [Feldman, Provan & van Gemund, 2009](https://ijcai.org/proceedings/2009/134) actively choose input settings to isolate faults. [Siddiqi & Huang, 2010](https://cdn.aaai.org/ocs/1204/1204-7385-1-PB.pdf) select measurement points for sequential diagnosis. [Pomeranz, 2012](https://doi.org/10.1109/TVLSI.2011.2138729) combines diagnostic test generation with observation-point insertion guided by unresolved fault pairs. A new probe that breaks a fault equivalence is established design-for-diagnosis practice.
* [Hauser & Bühlmann, 2012](https://www.jmlr.org/papers/v13/hauser12a.html) characterize interventional Markov equivalence under specified interventions. [Agrawal et al., 2019](https://proceedings.mlr.press/v89/agrawal19b.html) optimize experiments for a targeted function of a causal graph under design constraints. [Choo et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5340b0c0b76dc0115f5cc91c20c1251d-Abstract-Conference.html) explicitly distinguish causal graph verification from search. [Choo & Shiragur, 2023](https://proceedings.mlr.press/v202/choo23b.html) address unequal intervention costs. [Elahi et al., 2024](https://proceedings.mlr.press/v235/elahi24a.html) adaptively allocate finite samples. The deterministic response-table setting has no claim to infer general causal structure from observational data.
* A 2026 [preprint by Ahadi & Paynabar](https://arxiv.org/abs/2610.34493) certifies robust decisions despite partially identified moment models and returns an unresolved outcome when warranted. It treats a different statistical problem and makes clear that abstention with a mathematical certificate already has broader precedents.

### Learning to acquire informative tests

* [Janisch, Pevný & Lisý, 2019](https://cdn.aaai.org/ojs/4287/4287-13-7341-1-10-20190706.pdf) use deep reinforcement learning to acquire features or predict a terminal label at a cost. Their usual success signal rewards correct predictions. A certification task must reject an accidentally correct label when other explanations remain consistent with the transcript.
* [Brown, 2009](https://proceedings.mlr.press/v5/brown09a.html) analyzes approximations that discard higher-order information in feature selection. [Blanc et al., 2020](https://arxiv.org/abs/2010.08633) exhibit the weakness of individual-attribute impurity scores on parity targets and study a higher-order splitting criterion. [Chen & Waggoner](https://arxiv.org/abs/1703.08636) formalize substitutes and complements among signals. A generic example in which individually uninformative tests are useful together establishes little novelty.
* [Aronsson & Chehreghani, 2026, Example 1](https://arxiv.org/pdf/2605.05511#page=4) explain how a context feature only becomes useful by guiding later acquisitions. [Li, Dhali & Bouma, 2026](https://arxiv.org/abs/2609.32301) compare pairwise acquisition proposals under varying synergy with approximately fixed joint information. [Hu et al., 2026](https://arxiv.org/abs/2610.20532) audit evidence acquisition gaps using interaction scores. These are preprints. A stricter test controls every specified low-order contingency table exactly, fixes the universe of mechanisms and the final equivalence relation, and then exhibits unequal optimal certification values or disjoint optimal first actions.

## Code inspected

These are source-level comparisons of the indicated revisions. They do not report reproduced performance on the authors' workloads.

| Source at immutable revision | Behavior inspected | Comparison |
|---|---|---|
| [atpg-toolkit, faultsim.py](https://github.com/jack-mil/atpg-toolkit/blob/03f2cbe4b81ca25e92a7f4fa2d40d39ef2a3cb73/src/atpg_toolkit/faultsim.py#L35-L57) and [podem.py](https://github.com/jack-mil/atpg-toolkit/blob/03f2cbe4b81ca25e92a7f4fa2d40d39ef2a3cb73/src/atpg_toolkit/podem.py#L35-L59) | Deductive simulation collects detected stuck-at faults and PODEM can target an individual fault. | Detecting a deviation from a healthy circuit does not necessarily separate two faulty circuits. |
| [cwcf, env.py](https://github.com/jaromiru/cwcf/blob/0538db7319d7a7bc5d417206fb66ddaaedbc6e46/env.py#L43-L77) | Charges features and scores the predicted class against the sampled label. | A lucky true prediction can earn normal classification credit. |
| [MurTree, solver.cpp](https://github.com/MurTree/murtree/blob/129e0466acf43f5b4759fba8222800ce40aa32a3/code/MurTree/Engine/solver.cpp#L208-L235) | Caches tree subproblems by data, branch, depth and node budget, and handles leaves by misclassification. | Offers a reference for exact recursive decomposition and leaf objectives. |
| [OSDT, osdt.py](https://github.com/xiyanghu/OSDT/blob/d28ff434d5a90a1e49ffcbcab170c9ce457a605f/src/osdt.py#L344-L369) | Exposes regularization and search controls including a depth bound. | A sparsity penalty and a measurement cap express different preferences. |
| [STreeD, cost_sensitive.cpp](https://github.com/AlgTUDelft/pystreed/blob/11cdc8d029242fda7fc0142e628c3a602c3328a9/src/tasks/cost_sensitive.cpp#L14-L56) | Parses a misclassification matrix and feature costs including grouped tests and discounts. | The cost model must be stated explicitly. Fixed additive costs simplify the certification oracle. |
| [Coactive, ec2.py](https://github.com/coactivescience/cost-aware-active-learning/blob/33f29e85d3a464a75b4cda2d2202e3ef91b80c48/coactive/ec2.py#L49-L81) | For each test it subtracts a sum of cross-class edge masses under joint hypothesis-outcome weights. | For deterministic outcomes this omits an extra outcome probability in the expected remaining edge mass of the original EC² score. Use the paper's definition for that baseline. |

## What can a transcript certify?

Let $H$ be a finite set of possible mechanisms with strictly positive prior masses $p_h$. Each repeatable, state-preserving measurement $a$ in menu $A$ costs $c_a>0$ and deterministically returns $f_a(h)$. Each full signature $(f_a(h))_{a\in A}$ determines one block of a partition $P_A$. The version space $V$ consists of all rows consistent with the transcript.

Two rows belong to one block exactly when **every** adaptive policy sees the same transcript on them, conditional on the same private randomness. Induction suffices because equal histories lead to the same next action, and the full rows agree on that action. Conversely a differing column is itself a distinguishing experiment if its cost is affordable. A possibly unbounded menu, unmodeled fault or state-changing test invalidates this argument unless separately handled.

* A singleton $V$ certifies one mechanism.
* A nonsingleton $V$ with all signatures equal certifies the complete residual class. Every member of the block must still be in $V$ because every previous measurement also agrees on it.
* A version space spanning several blocks is unresolved. An exhausted budget cannot convert it into a certificate of observational equivalence. A pair of equal rows somewhere inside a larger $V$ does not prove the entire answer.

Even with unrestricted repetitions, a guessing rule has optimal success $\sum_{C\in P_A}\max_{h\in C}p_h$. Certified singleton recovery has ceiling $\sum_{C\in P_A,\ |C|=1}p(C)$. Residual entropy is $\sum_C p(C) H(p(\cdot\mid C))$. For a uniform prior it becomes $\sum_C |C|\log_2 |C|/|H|$. These three quantities answer different questions.

For a fixed partition $P$, define $S(A,P,b)$ as optimal probability of a transcript contained in one target block by budget $b$. An unnormalized dynamic program on nonempty $V$ is

$$
D(V,b)=\max\left\{
 p(V)\mathbf{1}\{\exists C\in P,\ V\subseteq C\},\
 \max_{\substack{a\in A,\ c_a\le b\\ a\ \mathrm{splits}\ V}}
 \sum_{y:\ V_{a,y}\ne\varnothing} D(V_{a,y},b-c_a)
\right\},
\qquad V_{a,y}=\{h\in V:f_a(h)=y\}.
$$

The empty action maximum contributes zero. Every policy can stop or make an affordable query and then choose one continuation per outcome. Uninformative actions cannot improve the value under these assumptions. This proves the recurrence by induction on the number of affordable informative actions. Use $S(A,P,b)=D(H,b)$. For a target partition different from the menu partition, success means that the transcript implies a target block. It need not enumerate all the rows in that block.

A minimal witness for a *known* row $h$ covers all alternatives outside its block with tests from $A$ whose responses differ from $h$. This is a weighted set cover. For a hidden row the agent must choose one decision tree before seeing the responses. For instance, in an equality search with $n\ge 3$ hypotheses and one yes/no test per hypothesis, each row has a one-test witness. The best one-test tree certifies only one row under the uniform prior.

## What changes when a single experiment is added?

Let $A_+=A_-\cup\{e\}$, with all old outcomes and costs unchanged. Set $P_\pm=P_{A_\pm}$ and $S_\pm(b)=S(A_\pm,P_\pm,b)$. The new partition refines the old one. Write $B$ for the fixed common budget, $c$ for the new test cost, and $\delta$ for the prior mass of old blocks split by $e$. Define three counterfactual values.

| Symbol | Allowed actions | Target |
|---|---|---|
| $U$ | Old menu | New blocks $P_+$ |
| $R$ | Expanded menu | Old blocks $P_-$ |
| $F$ | Choose $e$ first, then old tests | New blocks $P_+$ |

Use $F=0$ if $c>B$. All results in this section concern certification probability. A policy optimizing acquisition penalties or speed bonuses can differ.

### Fixed resolution and changing resolution

Each fixed target can only become easier as actions are added, since the old policy is still feasible. At a fixed menu, requiring a finer resolution can only decrease success. Suppressing the common argument $B$,

$$
S_+-S_-=(R-S_-)-(R-S_+)=(S_+-U)-(S_--U).
$$

Each parenthesis on the right is nonnegative. The decompositions use different reference targets. The observed change alone cannot measure the value of extra information. Under a fixed objective such as singleton certification, adding a test cannot hurt the optimum.

Keeping the weak policy and accepting only its leaves that still certify gives $U\ge S_--\delta$. If $c\le B$, run the old policy at budget $B-c$ and query $e$ as well. This proves

$$
S_+(B)\ \ge\ \max\{S_-(B)-\delta,\ S_-(B-c)\}.
$$

The second bound is sharp. Let the hidden state be two independent fair bits $(x,y)$ with unit test costs and budget one. Only $x$ is visible in the old menu. Adding a test revealing $y$ changes native certification from one to zero. Previously every observed $x$ certified a two-element class. Now each branch leaves two *distinguishable* rows. The first bound is also sharp. Take uniform rows $(x,y)\in\{(0,0),(0,1),(1,0)\}$ with the same menus. Both tests on their own isolate exactly one of the three rows, so the drop is precisely $\delta=2/3$.

### The value of choosing when to measure

If $c\le B$, conditioning on the outcome $z$ of $e$ turns the strong target into the old partition restricted to that fiber. Hence

$$
F=\sum_z p(z)\,S(A_-,P_-,B-c\mid e=z).
$$

Terms with probability zero are omitted. The conditional problem uses the posterior restricted to the fiber. Evaluating the weak policy after $e$ while ignoring $z$ shows $F\ge S_-(B-c)$.

**Timing bound.** The optimal policy satisfies
$$
\max\{F,U\}\le S_+\le\min\{1,F+U\}.
$$

**Proof.** Both restricted policies are feasible. Divide successful paths of an optimal tree into those that query $e$ and those that never do. For the latter, cut off the tree at each occurrence of $e$. This produces a policy using old tests only, so their total successful mass is at most $U$. For the former, query $e$ at the root, save its result, replay the old tree, and supply the saved result when requested. Truncate a replay if the next action would exceed the remaining budget. Each path that originally queried $e$ still fits because its final cost is unchanged and costs are nonnegative. Early access to $e$ cannot invalidate a correct decision for a fixed target. Thus these paths have total successful mass at most $F$. Adding the bounds proves the claim. Randomization is immaterial because one can condition on the private coins.

The timing benefit $\tau=S_+-\max\{F,U\}$ lies in $[0,1/2]$. To see the upper bound, combine $\tau\le\min\{F,U\}$ with $\tau\le 1-\max\{F,U\}$. Writing $(a)_+=\max(a,0)$ separates three contributions,

$$
S_+-S_-=\tau+(F-U)_+-(S_--U).
$$

If every old block splits, no old-only path certifies a new block. Then $U=0$, and querying $e$ at the root is optimal. If the distribution of the new outcome is also identical in every old block, the old block posterior is unchanged so $S_+(B)=S_-(B-c)$. For partially split menus, deciding **whether** to use the probe can matter as much as half the probability mass.

The following sharp example has uniform rows, unit costs and budget two. The old menu is $(t,x)$.

| Row | $t$ | $x$ | Additional test $e$ |
|---|---:|---:|---:|
| A | 0 | 0 | 0 |
| B | 0 | 1 | 0 |
| C | 1 | 0 | 0 |
| D | 1 | 0 | 1 |

Query $t$ and then $x$ on the zero branch or $e$ on the one branch. All four rows are certified. Without $e$ only A and B can be certified. Choosing $e$ first certifies D, leaving a single test to distinguish A, B and C. Either old test certifies one more row. Thus $U=F=1/2$, $S_+=1$ and $\tau=1/2$.

This argument assumes that the added capability is exactly one query with a fixed, outcome-independent cost. If a physical instrument enables several separate actions, the fixed-target decompositions survive with nested menus. The first-or-never bound need not apply to the entire instrument.

## Which summaries lose information?

### Two measures suffice for shallow trees

Fix two finite tables with the same indexed actions and costs. At every subset of at most $k$ tests, compare the full joint outcome histograms under both of the following measures.

1. The actual prior over rows.
2. Counting measure over distinct full signatures, one vote per block.

If both sets of histograms agree, every fixed tree of depth at most $k$ has the same probability of certifying the full signature in both tables. A leaf fixes the outcomes of at most $k$ actions. The first measure gives its mass, and the second gives the number of distinct signatures inside it. Certification means exactly one signature is left. The claim follows by summing the successful leaf masses. As the feasible trees coincide, the optimized values and the value conditional on any fixed first action agree as well. For a uniform prior and only singleton blocks, the second comparison follows from the first. If the relative weights for singleton and ambiguous certificates differ, compare successful mass separately for each block size as well.

The underlying decision-tree observation that a shallow leaf is a conjunction of few coordinate tests is standard. See [Hatami, *Analysis of Boolean Functions*, §24.3](https://cs.mcgill.ca/~hatami/Boolean_function_analysis.pdf#page=152). The second measure is particularly useful for certification because raw observation frequency alone does not count the hidden signatures surviving a path.

### Extending a binary example to any order

Suppose two finite tables with identical old actions differ only in their added bit $e$, with matched one- and two-way histograms under both measures. Assume their full partitions on named rows coincide. For any $k\ge 2$ put $d=k-2$, make $2^d$ copies of each row indexed by independent uniform bits $r_1,\ldots,r_d$, and give each copy its row's mass divided by $2^d$. Add $d$ old actions reading the bits separately and replace the new action with

$$
e'(h,r)=e(h)\oplus r_1\oplus\cdots\oplus r_d.
$$

Under unit costs, all joint histograms through order $k$ match and the optimal native certification probabilities at budget $b+d$ equal the respective base values at $b$. Both partitions become the old or new base partition crossed with fixed mask bits.

**Proof.** Any set omitting the added test agrees by construction. Any set including it but missing a mask bit sees a fair added outcome independent of the other measured coordinates. A set containing the added test and all $d$ mask bits has space for at most one other original action. The base pairwise agreement applies. Counting distinct full signatures produces the same argument, since each signature has exactly $2^d$ masked copies.

To achieve the base value, first measure the $d$ added old coordinates, then simulate the base tree. For the reverse bound, any successful leaf must have queried at least $d$ of the $d+1$ measurements $\{r_1,\ldots,r_d,e'\}$. If fewer are read and $e'$ is absent, an unread bit can change. If $e'$ was read, two unread bits can flip together. Both transformations leave the transcript invariant while changing the target block. The first $d$ distinct readings among these measurements are fair independent bits conditional on $h$, even under adaptive ordering. Internally simulate them as private randomness. A final reading of the remaining coordinate, if requested, can be reconstructed by querying the original $e$ once. Replay all other original actions normally and truncate if the projected cost exceeds $b$. Every successful path paid at least $d$ extra unit costs before projection, so truncation loses none of those successes. The projected tree certifies the base block on each such path, since any compatible base row has a mask extension producing the same readings. In the weak menu all $d$ coordinates are mandatory and the same proof is simpler.

Thus a gap at depth three extends to depth $k+1$ with exactly matched statistics through order $k$. This reduction preserves optimal values. It need not preserve disjoint optimal root actions because reading mask bits first is always possible.

## Practical checks for a defensible comparison

1. **Run through all hidden rows within a table.** Conditional on a deterministic policy this integrates out hidden-world sampling error exactly. For learned policies distinguish deterministic decoding from sampled performance, and quantify uncertainty across independent generators and training seeds.
2. **Make certainty falsifiable.** With two surviving rows of different signatures, an assertion of impossibility must fail. With indistinguishable rows, a lucky singleton claim must fail. Counterfeit support lists must fail even if the true row appears in them. A duplicate probe cannot buy credit.
3. **Check the target of every baseline.** For EC², normalize the prior once at the parent. Write $W(S)=\big(p(S)^2-\sum_{C\in P}p(S\cap C)^2\big)/2$. The score for test $a$ is $[W(V)-\sum_y p(V_{a,y})W(V_{a,y})]/c_a$. Renormalizing each child or omitting the outcome probability changes the score. With $n$ equally weighted singleton targets and binary tests, the numerator simplifies to $(3-2/n)p_0p_1/2$. Equal-cost entropy and EC² then induce the same strict ordering.
4. **Separate timing from immediate availability.** Always using the extra instrument and never using it can both perform poorly even when the optimal policy succeeds with certainty. Report the gap to the stronger of the two restricted oracles.
5. **Evaluate the role of representation.** Exact version-space updates or verifier-provided terminal answers are substantive assistance. If a learner receives them, describe the result as learning experiment selection conditional on this assistance. Hold this assistance fixed across training methods.
6. **Test a weaker explanation for transfer.** Compare the learner with greedy entropy, matched-depth lookahead, and a control with pairing broken but action menus, marginal frequency, reward, optimizer settings and training compute held fixed. Reject a claim of general experimental reasoning if inexpensive summaries or a hand-written rule explain the same gains.

