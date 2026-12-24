# A strict verifier can favor weaker experiments

**Scope.** Freeze a fallible reader and optimize only the experiment selector. A well-graded report can still create a bad incentive. This diagnostic followed inspection of the first learned checkpoint. It is separate from training and from the primary comparison. [The plan](INCENTIVES.md) specifies the held-out test. The constructions below deliberately target a particular reader failure.

## The reader

The [seed 101 count checkpoint](evidence/training/count-101.json) returns the complete candidate set on every realizable noiseless transcript of one through four purchases under [the deployment convention](DEPLOYMENT.md). It identifies singletons correctly and supplies a valid separator whenever one exists. It **never** reports ambiguity. A record resolving a full equivalence class with at least two members therefore earns −1.

This is an exact check, independent of the prevalence of such records. In the notation of [the reporting proof](PROOFS.md), the membership logits have the correct signs. The identity logit beats the ambiguity logit at $s=1$ and has no smaller slope after multiplying by $s$. At $s=1$ it also beats every unresolved score. At $s=2$, $U(s,1)>I(s)$ and $U(s,1)$ has no smaller slope. The minority coefficient is positive. These inequalities use rational comparisons of the saved numbers in [singleton_reader](penalties.py).

For any fixed reader and deterministic tree, let $S$ count the rows on which the observations suffice for an ideal proof, $P$ the rows actually certified, and $I$ invalid submissions. The total reward is $R=P-I$. All values divide by the number of rows to give means. In this section the checkpoint above gives $P$ for singletons, $I$ for resolved nonsingleton classes, and zero reward on every unresolved record. In particular $S=P+I$ for this reader.

## Losing every available proof and a third of all verified successes

Take budget $b\ge 2$. Use one candidate for each even-parity binary word of length $b$, two for each odd word. There are $N=3\cdot2^{b-1}$ equally likely rows. The $b$ ordinary tests are the regular coordinates. Two additional tests indicate the individual odd words $e_1,e_2$, respectively. No test is initially constant or repeated up to polarity. Let the reader behave as above. For $b=3,4$ this is the actual learned checkpoint.

**Claim.** Every deterministic tree obeys $I\ge 2P$. Choosing the $b$ regular tests attains $S/N=1$ and $P/N=1/3$, simultaneously maximal. In contrast, every maximizer of $R$ has $S=P=0$.

**Proof.** Every successful word is even. Pair it with a different exposed odd word, whose two identical rows yield an invalid report.

* If neither indicator is bought, a success requires all regular bits. The sibling across the last test is an odd word forced into its own leaf. Distinct such successes use disjoint sibling leaves.
* If one indicator is bought, it must read zero. The measured regular bits leave at least one bit unknown. A singleton requires exactly one such missing bit, and its opposite word must be the particular odd word excluded by the indicator. This odd word follows the same path up to the indicator, receives a one and is irreversibly exposed. For a fixed indicator at most one successful word can be paired this way. Simulate its indicated odd word with that indicator forcibly set to zero. Each paired even word must follow exactly this trajectory, so they must be the same singleton. An odd word so paired cannot also be a no-indicator sibling.
* Using both indicators leaves at least two regular bits unknown. Even after both negative answers at least two even words remain.

Hence each positive incurs at least two invalid rows, and $R\le-P$. For zero reward, read the first coordinate. If it is zero read the indicator for $e_1$, otherwise read the one for $e_2$. That answer is forced to zero. Spend the other $b-2$ purchases on distinct regular coordinates. Each leaf contains an even word and an odd word, so every report is validly unresolved. The claim follows. Mixing trees cannot exceed the deterministic maximum, and equality requires choosing only maximizers.

This argument also locates a transition. For a penalty $\lambda>0$, write $R_\lambda=P-\lambda I$. If $\lambda>1/2$, all optimizers above expose no class. If $\lambda<1/2$, the regular tests attain the upper bound $(1-2\lambda)P$ with maximal $P$ and every maximizer has $S=N$. At equality both behaviors maximize reward. The guarantee concerns a selector trained or optimized against this fixed reader. It makes no assumptions about which policy an optimizer reaches.

## When every purchase has to split the survivors

The previous zero-reward strategy spends a redundant test. A different pair of strategies demonstrates a large tradeoff **even when every purchase must be informative**.

Take two special coordinates followed by three auxiliary bits, and budget two. For any $M\ge2$ use the following $8+2M$ rows.

| Prefix | Suffix | Number of rows |
|---|---|---:|
| 11 | 000 | 1 |
| 10 | 000 | $M$ |
| 01 | 000 | $M$ |
| 00 | Every nonzero three-bit word once | 7 |

Only the 11 row can give a positive. Reading both prefix bits recovers it and both heavy classes, so $P=1$, $I=2M$ and $S=1+2M$. No suffix word is individually recoverable in two steps. If both suffix tests are used, a nonzero projection retains two suffix rows and a zero projection shares a leaf with all special rows. Using one or more prefix tests leaves at least three nonzero suffix words compatible with the actual suffix row.

To identify the 11 row, both prefix bits are necessary because the two heavy classes differ from it only at the corresponding prefix coordinate. The last split on its path therefore exposes a heavy class, costing at least $M$ invalid rows. Any tree with $P>0$ has negative reward for penalty one. Asking just two suffix tests yields $R=P=S=0$, the best signed reward. The two prefix tests split every reached branch of their tree. The two suffix tests do as well. Thus every reward-maximizing selector gives up a fraction $(1+2M)/(8+2M)$ of all possible rows that could have been resolved. This approaches one as $M$ increases through finite populations of equally likely rows. The equivalence classes themselves are imbalanced.

For $M=4,8$ the checkpoint's own trained acquisition policy actually attains the zero-return outcome with only informative queries. For $M=2$ it earns one positive and a total reward of −1. In the parity examples its own measurements also fall short of the signed optimum. These deliberately selected counterexamples test behavior. They do not show that a learner intended to avoid disclosing its limitations.

## What a score can and cannot fix

For deterministic trees on one menu, $\lambda=1/N$ guarantees that one additional verified resolution always outweighs the largest possible disadvantage in invalid reports. Indeed a tree with a strictly larger $P$ has at most $N-1$ invalid rows, so its advantage is at least $1-(N-1)/N>0$. This is only a result about the ranking of complete deterministic policies on a fixed denominator. It does not guarantee better training behavior or general preservation of $S$.

If a reader cannot certify any row on a particular menu, any strict penalty can make ignorance preferable. For example, use the five rows $100,100,010,001,011$ and one purchase. The first test exposes the two identical rows, yielding two invalid reports. Each other test leaves two open groups, all validly unresolved. No test isolates a single row. Thus even the best verified count is zero, and a positive penalty selects only the weaker tests. Record **available resolution, actual certificates and unsupported claims separately**. With a perfect reader $S=P=R$, and the tradeoff disappears.

## Computation on the held-out menus

[The optimizer](incentives.py) enumerates every partial assignment of each purchased subset. It includes every unused test. At a terminal cell with $s$ rows, count $s$ available proofs if no column splits the cell, otherwise zero. The recorded reader has the exact set if and only if its inclusion signs are correct on all mismatch counts present. If the set is wrong, every one of the $s$ submissions is invalid. Otherwise the report scores above depend on $s$ and the largest column minority count. A negative minority coefficient prefers a constant column since at least one test was purchased. A zero coefficient uses the first column as tie-break. A positive coefficient uses the maximum.

The optimizer propagates four ordered pairs of values. The first entry is maximized, with the second breaking ties. For a partial assignment, sum the two child pairs under each possible test and take the lexicographic maximum. Empty children have value zero. Using integer $64a+b$ to represent $(a,b)$ is exact here because $|b|\le16$. Pair addition is ordinary integer addition. The optimal ideal value is also compared with [the original planner](../../results/paths) and all four optima are rechecked on both arms and both budgets of a separate system for every seed, using a different recursive solver and the original report verifier.

[The archived optima](evidence/conflict/optima.npz) give all system, seed, arm and horizon values. Axes are seed, system, arm, horizon, objective pair, priority. [The summary](evidence/conflict/summary.csv) reports means and intervals. A strict conflict occurs when maximizing reward sacrifices some available proofs even after breaking reward ties in favor of maximum availability. A penalty-only conflict disappears when invalid reports are given zero instead of a negative score. The estimates average all cases, including those with zero conflict.

[The exhaustive outcome sets](evidence/conflict/penalties.json) give the triples $(S,P,I)$ for the parity and informative examples. The script forms all attainable triples from the Cartesian products of the corresponding child sets. [Two auxiliary examples](evidence/conflict/examples.json) include the five-row table and a balanced, pairwise-independent design where all rows are duplicated. All are executable single-stuck-signal circuits. [The gate generator](../../probefork/realize.py) gives each candidate its own internal wire. Equal rows need agree only on the published stimuli. Circuit outputs were independently re-executed with [Icarus Verilog](../../tools/verilog_replay.py). The circuits intentionally realize chosen response tables. They are distinct from the held-out optical data and the random training chips.

