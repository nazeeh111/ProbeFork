# Has this pair of deployed trees beaten every common first test?

[Check a worked circuit](problem.json) with only Python 3.11 or newer. Run from the repository root.

~~~sh
python -IBS tools/common/check.py tools/common/problem.json tools/common/paths.json tools/common/proof.json
~~~

The deployed trees choose tests 5 and 2. Each certifies 6 of 16 possible rows. Any pair required to make the same opening purchase certifies at most **11 of 32** in total, even with optimal and entirely different continuations. The output `strict_win` proves a gain of exactly $1/32$. No trained weights, stored value functions or optimizer calls are needed to check this result.

This example is the first circuit in the stress set, `stress-circuit-00000`, using `step_hybrid:101`. The [recorded actions](paths.json) cover every truth. The [261-byte proof](proof.json) specifies eight states to refine and gives two feasible trees that both start with test 6, certifying 6 and 5 rows. It only has to prove the maximum. Individual alternatives can retain slack.

| First test on both menus | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reconstructed upper limit | 11 | 11 | 11 | 11 | 10 | 11 | 11 |
| Separate exhaustive optimization | 10 | 10 | 11 | 10 | 9 | 10 | 11 |

## Score and proof boundary

The columns predict binary results for a fixed, exhaustive population of $N$ equally likely rows. A success isolates one **complete response class**, which can contain several mechanisms. Measurements have unit cost, the two arms have the same indexed menu width, and the same budget holds on every path. There is no corruption. These are the selection tasks in the [planning study](../../experiments/LOOKAHEAD.md), with the exact reader supplied.

Let $D_i$ count successes of the deployed tree on arm $i$, replaying all its actions. Let $Q_i(j)$ be the optimum after requiring first test $j$, including that test in the budget. The comparison is

$$
 G=\frac{D_A+D_B-C}{2N},
 \qquad C=\max_j\{Q_A(j)+Q_B(j)\}.
$$

Even a randomized opening distribution shared by both arms cannot exceed $C$ in expectation. Its average is a convex combination of the corresponding forced sums. This is a demanding comparator because $j$ may be chosen afresh for every system. In the study's opening margin, the two deployed counts are replaced by the best possible counts after the deployed choices. That margin upper bounds $G$. Here the policy must actually complete its trees.

The caller supplies the problem and deployment separately from the proof. Bit $i$ of column $j$ is the result for row $i$. For each arm give one action sequence per row, padded to the budget by $-1$ after stopping. The [checker](check.py) rejects different actions or stopping choices after the same observable history. It also rejects invalid types, repetition, non-splitting deployed actions and resumption after stopping. It computes final equivalence from the public columns. The certificate concerns the supplied trees. It cannot authenticate their origin, identify a policy from its behavior, or establish that a real apparatus follows the model.

## Why the certificate works

The lower witness is an ordinary pair of trees with the same first purchase. Each internal node is `[test, zero_child, one_child]` and `null` means stop. The checker executes these trees, including both answers wherever possible. Its count $L$ is attainable. A forced first action may be constant. Later constant actions can always be deleted without reducing the score.

The upper proof gives a list of states `[arm, remaining_budget, survivor_mask]`. At every proposed shared first action the checker sums four child bounds. A listed state must be reachable and nonterminal. There the checker examines every distinct nontrivial bipartition, takes the sum of child bounds and maximizes. A repeated test is constant, so the survivor mask and remaining budget suffice. A single class earns its entire mass. An unresolved state at zero budget earns zero. At an unlisted state use either of these upper bounds.

1. **Capacity.** There are at most $2^h$ leaves after $h$ more binary tests. If more than $2^h$ classes remain, some leaf must mix classes. At most the $2^h-1$ heaviest classes can be certified. Otherwise the total row count suffices.
2. **Disjoint distinguishing sets.** For a candidate word $w$, give every other surviving word $v$ the set of tests where it differs from $w$. Pack pairwise disjoint sets greedily by increasing size, breaking ties by integer word, with test zero the low bit. Along the path of $w$ each purchase can eliminate at most one packed rival. If the pack size exceeds $h$, then $w$ must fail. Furthermore, at most $h$ members of this pack can succeed anywhere, since any rival still following $w$ ends in a mixed leaf. Remove all such forced-failure centers from the eligible classes. For each oversized pack separately, retain at most its $h$ heaviest eligible rivals and all eligible outsiders. At least one leaf is mixed, so sum the $2^h-1$ largest remaining masses. Take the smallest of these bounds and capacity. This uses only necessary conditions. It requires neither optimal packing nor a claim that all the allowed masses can succeed jointly.

Induction on $h$ gives an upper bound $U$ on $C$. If $D_A+D_B>U$, the gain is positive. If $D_A+D_B\le L$, there is no strict win. Otherwise the answer is `unknown`. Equal endpoints certify the entire comparison, including ties.

Packing is a standard lower bound for hitting sets, as in [Bläsius et al.](https://arxiv.org/pdf/2110.11697). Optimal tree search with cached bounds has extensive precedent, including [MurTree](https://jmlr.org/papers/v23/20-520.html). This implementation uses these ideas to supply independently checkable evidence about deployed policies. We make no priority claim for those techniques.

## Generate a certificate

~~~sh
mkdir -p work/common
python -BS -m tools.common.search tools/common/problem.json tools/common/paths.json work/common/partial.json --limit 0
python -BS -m tools.common.search tools/common/problem.json tools/common/paths.json work/common/decided.json --decide
python -IBS tools/common/check.py tools/common/problem.json tools/common/paths.json work/common/decided.json
~~~

With zero expansions the example returns `unknown`. The second call continues until the decision is settled. Omit `--decide` to seek an exact ceiling independent of the supplied policy. Pass `--capacity-only` to remove the packing refinement.

The [producer](search.py) starts with the shared root and bounds on its children. A state with at most $h+1$ distinct words can certify all of them. Each informative test reduces their count along either branch by at least one. Other unresolved states start with lower value zero. The search selects a highest-upper-bound action and descends into its child with largest remaining interval. Expanding a state adds every distinct split. Child lower and upper sums propagate to their ancestors, retaining the initial analytical upper bound if stronger. Different paths can reuse a state. Any stale interval remains conservative, and revisiting a state refreshes it. A finite acyclic graph and integer bounds ensure eventual exactness without a cutoff. Each descent either expands a previously unopened state or tightens a bound. When writing the proof, the producer omits subtrees whose initial local bound still suffices.

## Stress results

The [evidence](certificates.jsonl.gz) covers 208 systems, 141 policy and seed combinations per system and all 32 arm–truth outcomes for each pair. This gives 29,328 deployed comparisons and 938,496 trajectories. One shared ceiling suffices for every policy on a given system. These samples were selected to have disjoint sets of count-optimal first tests. Their win frequencies are conditional on that selection.

| Hybrid rollout | Circuits, three tests | Diffraction, four tests |
| --- | ---: | ---: |
| Systems × seeds | 128 × 12 | 80 × 12 |
| Strict wins / ties / losses | 1,146 / 325 / 65 | 830 / 128 / 2 |
| Mean deployed gain in percentage points | +2.281 | +3.630 |
| Descriptive 95% interval (points) | [1.874, 2.629] | [3.197, 4.053] |
| Wins certified by capacity alone at the root | 0 | 0 |
| Wins certified with packing before any refinement | 29 | 195 |
| Exact ceilings from packing before any refinement | 3 / 128 | 16 / 80 |

For example, on `stress-optics-00016`, `step_hybrid:101` certifies all 32 outcomes. Capacity allows 32 for the shared action too. Packing alone limits the shared policy to 30, and the feasible witness attains 30. The [summary](summary.json) also retains weak and negative results. Direct paired selection has gains of $-4.610$ and $-3.213$ points. For uncertainty estimates see the paired resampling in [the planning tables](../../results/lookahead/tables/realized.csv). The intervals resample whole optimization seeds and apparatuses independently with replacement, preserving both arms and every possible truth within each draw. We use 10,000 draws, retaining all seed–apparatus combinations. This check reuses the original policies and outcomes without retraining.

### Work saved and overhead

Counts below omit the mandatory joint root. An expansion examines the action splits at a distinct nonterminal state. Visits also include terminals and states settled by bounds. These diagnostics measure recursion in the upper proof and exclude replay of the explicit lower trees. Search and checker have separate counts. The shortcut DP also stops at $h+1$ classes or fewer.

| Method | Circuit expansions | Optical expansions | Total visits | CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| Full memoized DP | 20,478 | 28,625 | 95,442 | 0.412 |
| DP with guaranteed-success shortcut | 17,572 | 21,949 | 95,355 | 0.464 |
| Capacity search | 5,725 | 1,716 | 47,491 | 0.767 |
| Capacity check | 3,625 | 932 | 34,368 | 0.279 |
| Packing search | 2,617 | 928 | 33,319 | 0.764 |
| Packing check | 1,208 | 183 | 19,178 | 0.600 |

The packing checker expanded 1,391 states across both cohorts, compared with 49,103 for full DP. Its proof averaged 284 bytes per system in compact JSON, excluding the public problem and policy. It used fewer recursive expansions than full DP on all 208 systems. The [single local timing run](timing.json) sums Python process CPU across both cohorts, including the checker’s lower-tree replay. It excludes loading, deployed path replay and serialization. Times depend on execution order, hardware and Python version. Packing took longer to check overall than full DP and both searches took longer to run. The benefits here are small independently checkable proof objects and the ability to stop early, with no general speedup claim.

## Replay and differential tests

~~~sh
python -BS -m unittest -v tools.common.test_common
python -B -m tools.common.study
python -B -m tools.common.compare
python -B -m tools.common.study --build --evidence work/common/rebuild
cmp tools/common/summary.json work/common/rebuild/summary.json
~~~

The [unit tests](test_common.py) use the standard library. They enumerate complete trees on all 255 nonempty three-bit supports paired with a changed projection, check both analytical bounds against enumeration on every three-bit multiset of one through six rows, test larger weighted instances, and reject malformed or hidden-information-dependent paths.

The last three Python commands require NumPy. The default [study checker](study.py) reads indexed columns from the public data, binds those to the named actions and reconstructs both proof types and all deployed counts. It does not call the search or use the stored optimum, posterior or rollout bounds. The optional [comparison](compare.py) then reads the stored optimal scores. It checks all 1,536 forced sums, 58,656 arm scores, 40 grouped results and the three worked example files against the original archives. This comparison also rebuilds all 40 deployment intervals by direct indexing of draws, using the original random seed. Search effort and DP counts are diagnostics. Rebuild to recompute them from scratch. Compare decoded records across compression library versions.

The proof file contains one gzipped JSON line per apparatus. The `binding` field hashes the compact JSON encoding of the identifier, problem, ordered deployment names and paths. `methods` holds both proof variants and producer statistics. `benchmark` stores the two exhaustive controls. `scores` follows the ordered `names` list of the summary. The digest detects accidental input drift. It supplies no proof of external provenance.
