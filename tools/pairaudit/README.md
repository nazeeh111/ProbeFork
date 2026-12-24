# Can both instruments certify the same case?

This independent implementation checks the [correspondence experiment](../../experiments/correspondence/PROTOCOL.md). One policy runs separately on each instrument. Each deployment uses only its local predictions and observations. The endpoint is the fraction of hidden cases for which **both** deployments produce enough evidence for a valid certificate. An ambiguity class earns credit when every surviving hypothesis has the same full response word.

## What isolated measurements can reveal

The eight-case example concerns two anonymous catalogs. An isolated sample gives observations on a fresh independent uniform case. The learner receives no physical identifier, metadata linking catalogs, or common random seed that would reveal which cases correspond. Those assumptions matter. Row indices aligned across catalogs would give away the correspondence. The paired data used for learning in this example consist of fresh cases from a single fixed world, with the same underlying case within each pair.

The ordinary columns are 63, 64, 3 and 243, with bit $i$ denoting the reading on physical case $i$. The last column is 234 on the left and 233 or 230 on the right. All three catalogs have the same eight distinct response words. Relative to the left catalog, the right catalog swaps cases 0 and 1 in world A or cases 2 and 3 in world B. The swaps preserve the original four readings. Even the identities of all cases isolated by any fixed subset agree across catalogs.

At a deployment budget of three readings on each arm, the [exact check](theorem.py) reconstructs 49 attainable local success sets. It allows stopping before resolution, which earns zero. The four maximal sets have masks 31, 79, 215 and 221 in the left catalog's local order. Represent a rule on the right by those same local words. Among all 2,401 pairs of rules, the best joint count is 6 in each world. No pair has a sum above 11 across the worlds. A single local rule used on both instruments attains counts (6,5) with mask 215 or (5,6) with mask 221.

Independent isolated samples have identical laws under both worlds, even if each whole local word is observed. With equal prior probabilities, the best blind expected certification rate is therefore $11/16$. A fair coin selecting a common rule at design time attains that value in either world. Without randomization or data the best worst-case rate is $5/8$.

With full paired words, half the cases disclose the world. The other half have the same observation probabilities in both worlds. For $h$ independent training pairs, the chance of no disclosure is $2^{-h}$. The equal-prior Bayes value is

$$
\frac34-\frac{1}{16\,2^h}.
$$

### Three readings per training pair suffice

This additional calculation follows inspection of the example. Both instruments read their last probe, and the right instrument also reads one ordinary probe. Let $D$ be the XOR of the two last-probe answers. Choose the ordinary probe once, by a fair coin, before collecting any of the $h$ training pairs. The indices below start at zero.

| Ordinary probe | Cases where the answer equals $D$ in A | In B | Decision |
|---|---:|---:|---|
| 2 | 8 of 8 | 4 of 8 | Choose A if all comparisons agree, otherwise B |
| 3 | 4 of 8 | 0 of 8 | Choose B if all comparisons disagree, otherwise A |

In either world, one coin outcome is always correct. The other errs with probability $2^{-h}$. Deploy the rule for the selected world. The error probability $2^{-h-1}$ costs one success out of eight when wrong, attaining the full-word Bayes value in each world. The same number is the randomized minimax value, since the worst-case value cannot exceed the equal-prior average. Four readings, probes (2,4) on the left and (3,4) on the right, also reproduce the full-word disclosure probability and the unchanged posterior on the remaining outcomes.

At most two readings in total per training pair convey no information about the world. The [enumeration](evidence/theorem.json) checks all 56 laws for zero, one or two fixed readings. For any adaptive second reading, the probability of each transcript is determined by one of those fixed-pair laws. Conditioning on earlier pairs extends the result to independent training cases. This bound is specific to the anonymous construction. The empirical experiment uses different apparatuses and provides full row correspondences for training.

## Why the objectives differ

Let $p_i$ and $q_i$ denote conditional certificate probabilities on row $i$ of one system at fixed weights. Index the $n$ rows uniformly. Independent action noise gives the registered objective $\sum_i p_iq_i/n$. Replacing the row registration by a uniformly random permutation gives $(\sum_i p_i/n)(\sum_i q_i/n)$. At fixed sampled trajectories the averaged rule integrates that permutation exactly, including any fixed points.

Each matched product contributes the sum of the two log-probability scores times that product. Averaging over $2n$ episodes therefore gives half the derivative of the corresponding product objective in expectation. The own-return rule gives the derivative of the mean individual success rate. A fixed scalar baseline has zero expected score contribution. These are acquisition terms before the common local entropy regularizer, clipping and Adam. An aligned-versus-own comparison changes both the reward objective and the relative scale of the acquisition term.

The [rational calculation](score.py) checks every binary outcome and all permutations on three example systems of three rows each. In two cases the marginal and permuted derivatives are both zero, but the aligned derivative is $+1/24$ or $-1/24$. The [receipt](evidence/score.json) also includes a case with nonzero marginal and permuted derivatives.

## What the second implementation found

All **48 fits** reproduced from the original seeds. The [complete verification](evidence/verify.json) covers 18,432 updates, 1,769,472 training episodes, 6,055,908 actual purchases and 882,684 learned action choices in the held-out evaluation. The alternative implementation shares the input bank, CPU stack and Adam optimizer. Its [manual first-update derivatives](evidence/initial.json) agreed with the recorded gradients to a maximum relative vector difference below $1.42\times 10^{-5}$. Six [deliberately altered records](evidence/probes.json) were rejected.

All 1,820 rows in the five reporting tables agreed, with maximum absolute numerical discrepancy below $5.6\times 10^{-17}$. The [analysis](../../docs/correspondence.md) gives both planned intervals and the leave-one-seed-out diagnostic. In the frozen plan, the best intersection achievable while maximizing both individual success counts is described as an upper bound. It applies only to designs attaining both individual maxima. A fixed triple on system `aperture-00017` exceeds that constrained count. The [regression test](../../tests/test_correspondence.py) reconstructs the counterexample.

## Reproduce

Run from the repository root. The first three commands require only Python. Use the project's [research environment](../../docs/reproduce.md) for the remainder.

~~~sh
python -B -I -S tools/pairaudit/theorem.py
python -B -I -S tools/pairaudit/score.py
python -B -I -S tools/pairaudit/cohorts.py
python -B -m tools.pairaudit.bounds
python -B -m tools.pairaudit.fit work/new-pair-refits
python -B -m tools.pairaudit.initial
python -B -m tools.pairaudit.probes
python -B -m tools.pairaudit.verify work/new-pair-refits
~~~

[The population check](cohorts.py) reconstructs detector intensities as sums of integer quadratures. It recomputes physical system identities and whole-table Hamming-distance fingerprints, including prior controls and both contexts. [The joint solver](bounds.py) encodes every attainable success set as a bit position. It retains dominated sets until the root, computes all proper subsets by a binary transform, and checks the selected maxima and the local policy at every recorded state.

[Training replay](fit.py) uses the separate [Python features and actor](../check_contexts.py) and the earlier audit's [sampling routine](../gradcheck/partner_fit.py). It reconstructs system and row exposure, Gumbel draws, permutations, score weights, moving baselines and optimization. For the shuffled rule it assigns the same product to both endpoints of each selected edge in a $16\times16$ matrix. [The first-update check](initial.py) also computes all derivatives in NumPy using the earlier audit's [manual chain rule](../gradcheck/backward.py).

Start with an empty directory for a full refit. A completed local receipt lets the same run resume after interruption. Trust only a cache you generated yourself. The full comparison shares the original inputs, CPU runtime and PyTorch Adam implementation. Exact training replay can depend on processor and library arithmetic. This is an internal check.

[The verifier](verify.py) checks classical, random, untrained and fitted actions using the original evaluation batching. It reconstructs terminal evidence and scores both instruments on the same truth. [The interval calculation](estimates.py) resamples complete matched seed rows and whole test systems, preserving both arms, budgets and every hidden case. It also explicitly expands every sampled Cartesian product for the two planned comparisons.
