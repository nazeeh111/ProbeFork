# What fixed experiment scores miss

Suppose you know how much every possible batch of measurements would narrow a uniform list of mechanisms. You even know the full joint probabilities for every pair of these measurements. Can you tell which measurement to take first? The [digital example](../examples/circuit/switch.json) and [its optical realization](../examples/optics/switch-plus.json) give a counterexample. The difference persists at arbitrarily high orders of joint matching.

## Definitions

Let $H$ be uniform on the rows of a binary response matrix $T$. A policy can buy one column at a time and observes the bit in that row. Every probe costs one unit. Repeating a probe gives the same result, so repeats can be omitted. Success means all rows consistent with the transcript belong to a single full-response class. In the two upgraded arms below all classes are singletons.

For a subset $S$ of probes, partition the rows by their responses on $S$. Write $P_T(S)$ for the **multiset of cell sizes**. This omits which word owns which cell. For any fixed subset, equality of this multiset preserves the distribution of posterior set size, since a cell of size $s$ has probability $s/|H|$. It preserves expected posterior entropy of the row, optimal probability of guessing the row and, when all full rows are distinct, exact certification. It need not preserve the labeled joint law of every outcome or utility functions involving particular named mechanisms. This equality does not extend to costs under early stopping.

## A finite pair

The ordinary probes are $a,b,c,d$. One further probe is available in configuration $+$ or $-$. Each episode contains just one configuration. These are the columns, printed top to bottom within each string with row 0 on the left.

| Probe | Predictions |
| --- | --- |
| a | `0101000011110110` |
| b | `0011101011101101` |
| c | `0000110101111111` |
| d | `0101111001000000` |
| positive | `1001000100111000` |
| negative | `0110000100000111` |

The ordinary probes give 13 classes. The three pairs $\{10,13\}, \{11,14\}, \{12,15\}$ become distinguishable in both configurations. The new reading has six positives in each. Its joint counts with all four old probes agree. Every one of the 32 indexed subsets has identical cell sizes between arms. Exhaustive adaptive search with three purchases gives the following optimal numbers of certified rows after forcing a first probe.

| First choice | a | b | c | d | New |
| --- | ---: | ---: | ---: | ---: | ---: |
| Positive | 4 | 4 | 4 | **5** | 3 |
| Negative | 3 | **4** | **4** | 3 | 3 |

Both fixed optima are 3 of 16. The adaptive optima are 5 of 16 and 4 of 16. With the same distribution over first actions, the highest possible sum of the two counts is 8, even with optimal continuation after seeing the first outcome. This costs at least $1/32$ averaged over the two equally likely arms. The bound follows by linearity in the common first-action probabilities. The maximum is achieved at a deterministic first probe.

The [ten-row example](../examples/circuit/spectrum.json) isolates another effect. Every subset again agrees in cell sizes, and every one- and two-test distribution agrees. Here the fixed optima are both 6 of 10. Adaptivity raises one to 7 of 10 and leaves the other at 6. One cannot even decide whether adaptivity has positive value from this information.

## Separation at arbitrary order

**Theorem.** For every integer $k\ge 2$, there are two menus differing in one binary test on $16\cdot 2^{k-2}$ equiprobable hypotheses. Both refine the common old partition into singletons. They have equal labeled joint laws on every subset of at most $k$ probes and equal cell-size multisets on **every** subset. Every common adaptive tree through depth $k$ has the same success on both. At depth $k+1$ the optimal adaptive success probabilities are $5/16$ and $4/16$. The optimal fixed probability in both arms is $3/16$.

**Construction.** Put $d'=k-2$ and add $d'$ independent fair bits $z$ to each original row. Keep all four old tests and add $d'$ old probes reading the bits individually. In place of the final test $e(H)$ use $e(H)\oplus z_1\oplus\cdots\oplus z_{d'}$. Call the $d'+1$ measurements consisting of the bit probes and this last test the shares. Each share is a unit-cost binary experiment.

**Matching.** Any proper subset of the shares is jointly uniform independent of $H$. Observing all shares is bijective with observing $z$ and $e(H)$. A subset of at most $k$ tests containing all shares includes at most one ordinary test. The two-probe check on the seed gives identical labeled laws. For any subset containing all shares, the seed cell-size multiset on the corresponding tests is repeated $2^{d'}$ times. Subsets missing a share have identical laws even with all ordinary tests. This proves both matching statements.

**Tight horizon.** Each leaf of any common depth-$k$ tree is a cylinder specifying at most $k$ responses. Its mass matches, hence so does its cardinality. A leaf succeeds exactly at cardinality one. Randomized policies follow by conditioning on their coins.

**Upper and lower bounds at $k+1$.** Asking the $d'$ bit probes and then running any three-probe seed policy preserves its success. Conversely each successful path needs at least $d'$ distinct shares. Otherwise even conditional on $H$ at least two values of $z$ agree. A seed policy simulates the first $d'$ requested shares by independent fair coins in the order requested. If the final share is requested, it spends one probe on $e(H)$ and computes that share by parity. It replays any ordinary tests directly. This reproduces the transcript law until three seed measurements have been spent, including interleavings in which the next observations can still be simulated without cost. Truncate only when a fourth paid measurement would be needed. No successful path is lost, since each costs at most $(k+1)-d'=3$ paid seed tests. On a successful path the simulated data entail $H$, because every seed hypothesis consistent with the paid measurements extends to some $z$ consistent with the observed shares. This proves the upper bound. For fixed subsets the simulator's paid subset is fixed, and the same argument gives the fixed optimum. The ten-row construction similarly keeps its $7/10$ versus $6/10$ gap.

## A policy bound that survives the lift

The new bit probes can be optimal first moves in **both** lifted tasks. One cannot simply assert disjoint optimal roots for $k>2$. Instead consider a policy that knows the initial labeled laws through order $k$ and the common target partition. The same rule starts each episode. Only at the current realized history can it also know **every fixed subset's conditional cell-size multiset**, the labeled one- and two-test conditional laws, its own past actions and observed bits. The menus have common action indices. No row IDs of current survivors, candidate-to-test mappings, physical configuration labels or other side information are exposed in this restriction.

Before the first ordinary test or the last distinct share, only $s\le d'$ shares have been observed. Condition on those observations. The remaining shares obey the same construction with $d'-s$ free bits and a known parity offset. Thus all of the conditional summaries above still match. The first $d'$ shares reveal only independent fair coins. Couple these coins between arms. The policy must therefore choose the **same distribution over the first paid seed probe** in the two simulations. The final share corresponds to seed probe $e$ regardless of which share was left to the end. Stopping earlier cannot succeed and can be charged zero. The seed bound applies with arbitrary optimal continuations, proving an average regret of at least $1/32$ for this restricted class at every $k$. It even holds if the agent is given the full response matrix after this first paid seed choice.

This bound is attained even by policies that receive no later matrix reveal. In breadth-first order with child zero first, the tree [b,c,a,a,d,e,e] certifies (4,4) and [d,e,b,b,c,a,e] certifies (5,3), counting original rows with e denoting the extra test. Each tree achieves the optimal mean. A fair mixture attains the minimax regret as well. Prefix the auxiliary probes and undo their parity in either tree to attain the same probabilities after lifting.

This is a limit on the indicated summaries. The benchmark itself supplies full predictions, which distinguish the configurations. In particular an agent that can regroup candidate rows by their actual response words can see more than a cell-size multiset. For example, the hypothetical branch b = 0 has different cell sizes on (d,e). A hypothetical query there gives [1,2,3] versus [1,1,2,2]. Even at a realized history, receiving fresh conditional three-test laws after buying all the auxiliary probes would identify the arm. The original zero word on (a,b,e) occurs once versus twice, after undoing parity. Either change to the information model would let an agent choose the correct optimal tree. The theorem does not forbid learning the right choices.

## Sharpness

[The minimum probe count](minimum.md) is k + 3. The only cells that can cause a difference in the last step at this minimum have four or five survivors. When the two multisets of full response words are compared after canceling shared words, each lift has exactly 2^k uncanceled words per side. This is minimal in the following restricted sense. Take a smallest projection with unequal labeled counts, of size s at least k + 1. Summing its nonzero signed count difference along each coordinate gives zero. Thus the difference alternates in sign by parity with constant absolute integer value at least one. Each side has at least 2^(s−1) excess words. This recovers the standard trade-volume bound. See [Ghorbani, Kamali, Khosrovshahi and Krotov (2020)](https://doi.org/10.37236/8367) for the known result and related classifications. This calculation gives no lower bound of 16 on the total number of candidates.

## Reproduction

The finite pairs were selected by searching for response tables with four rows on which the added test changes from one parity to its complement. Other rows include duplicated ordinary signatures split by the added probe. Permuting these duplicate rows within one arm changes no decision value. Both finite pairs are realized by explicitly constructed stuck-wire circuits and by equal-area aperture masks. The reference phase controls the last reading. The [scalable construction](realizations.md) also implements the lift with ideal phase gratings and parity circuits. It makes no laboratory validation claim.

Run the exhaustive check from the repository root.

```sh
python -m tools.check_hierarchy --through 5
python -I -S tools/verilog_replay.py examples/circuit/switch.json
python -I -S tools/optical_replay.py examples/optics/switch-plus.json --compare examples/optics/switch-minus.json --budget 3
```

[Source](../probefork/hierarchy.py) · [Finite checker](../tools/check_hierarchy.py) · [Independent simulator and solver](../tools/replicate.py)

