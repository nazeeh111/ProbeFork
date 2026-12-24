# Replaying transfer to larger menus

This is a second implementation of the [frozen transfer protocol](../../experiments/namedsix/PROTOCOL.md). It reads the six-test population and the separate [seven-test witness](../sixcheck/seven.json). It imports no study modules. The core audit needs Python 3.11 or later and NumPy 2.

~~~sh
python -m tools.transfercheck
python -m unittest tools.transfercheck.test_audit tools.transfercheck.pointwise.test_bounds
~~~

Add `--weights` to regenerate all 216 score vectors for each bank. This requires PyTorch, safetensors, the original model files and the size-transfer checkpoints. Bitwise comparisons require compatible CPU arithmetic and library versions. Add `--parity` to build the original C++17 training encoder as an external comparator in `work/transfercheck`. It is never used for the transfer inputs. The [full receipt](verified.json) uses both checks.

~~~sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m tools.transfercheck --weights --parity
~~~

For a smaller check, use `--inputs` to verify the supplied tasks, controls and observation limits alone. The default root is `results/namedsix`. The `--strict PATH` option selects the directory containing the size-transfer study's `weights` folder.

The two banks contain 7,488 and 760 inputs. The CPU check covers 1,781,568 logits from 180 checkpoints and 36 initializations. Native parity covers 59,988 input vectors. Replay compares 47,088,000 six-test and 2,197,440 seven-test combinations of policy, arm and priority. Each comparison includes both direct and replanned execution. The `row_executions` counts include every hidden row represented by those trees.

The receipt's `artifacts` entries hash the files themselves. The separate [deployment manifest](../../results/namedsix/evaluation.json) hashes sorted array names, types, dimensions and uncompressed values. The verifier checks the deployment manifest. The `--weights` flag also checks the model digests. The verifier compares exact fraction strings and allows absolute error at most 10⁻¹³ in decimal columns.

## Why the two kinds of matching matter

Among 1,520,640 ordered six-test pairs, the full inputs agree at every corresponding opening test for 1,105,920 pairs (8/11). Ignoring test order makes the two menus indistinguishable in 1,152,000 pairs (25/33). The difference comes from sizes 28 and 30. All restricted root inputs match position by position. The seven-test example has two different full menus and identical restricted inputs.

The receipt records these two comparisons as `full_same` and `full_unordered`. Each `full_equal_only_after_sorting` entry gives the one-based record within its size, the weight, the two sequences of zero-based feature IDs and the forced counts. Sorting the ID lists removes the difference. The two vectors of forced counts still have disjoint maximizing sets.

The verifier sums exact continuation credits for every occurrence of a candidate feature, dividing by the multiplicity of that feature in the menu. It chooses the best feature **after** combining all arms with the same multiset. The optimum whole-menu rule on restricted inputs matches the per-pair shared-opening value. On six tests, the full-menu bound still falls below the oracle. These bounds apply to the direct opening. A replanner can inspect later states when selecting its first test.

## The extra cost of scoring one test at a time

The [pointwise check](pointwise/__main__.py) is an additional retrospective calculation. It maximizes the expected certification rate of the opening with exact continuation, allowing an arbitrary real-valued function of one candidate's observation. It checks the two banks separately.

~~~sh
python -m tools.transfercheck.pointwise
~~~

| Observation | Whole-menu optimum | Single-test score optimum |
|---|---:|---:|
| Six tests, full | 448373/4667520 | 27502763/294053760 |
| Six tests, restricted | 5368483/58810752 | 5368483/58810752 |
| Seven-test example, full | 7/76 | 7/76 |
| Seven-test example, restricted | 3/38 | 3/38 |

**Upper bound.** Consider all tests optimal in at least one arm. When each of those tests has the same features in both arms, their relative ranking is fixed by the scalar score and common tie priority. Their highest-ranked member cannot be optimal on both arms, because the optimal sets are disjoint. At least one certification is lost in the sum over arms, even if another test changes score. This argument holds separately for every priority.

On the six-test census, this obstruction applies to all 1,105,920 pairs with identical indexed features and another 215,040 pairs. The [pointwise receipt](pointwise/verified.json) lists the 14 additional representatives, each of weight 15,360. Four have size 26, six have size 28, and four have size 30. Only the replaced test changes features on these representatives. Losing one certification costs $1/(2n)$ on a pair of size $n$. The extra loss relative to the whole-menu rule is exactly

$$
\frac{15360}{2\cdot1520640}\left(\frac{4}{26}+\frac{6}{28}+\frac{4}{30}\right)
=\frac{1369}{540540}.
$$

**Attainment.** A fixed ordering of feature IDs supplies a scalar score. The checker derives those IDs directly from each arm's response words, then verifies that the order reaches the bound on every pair and priority, including repeated copies of the top feature. It also checks a separate whole-menu construction. For each unordered multiset, it intersects the sets of features that attain the required value at every occurrence and for every copy. Each intersection is nonempty. For identical indexed menus the required value is the optimal shared sum. Otherwise it is each arm's own optimum.

The score tables witness what an unrestricted function on this finite input bank can do. They were chosen after seeing the tasks. No claim about whether a specific neural network can learn or represent these orders follows from this calculation.

## What the checks cover

* [Inputs](inputs.py) reconstructs the two ordered supports, all named singleton sets, every batch profile, and the labeled counts through order two. It verifies orbit weights and distinctness under all common flips, permutations of the ordinary tests, and exchange of arms. It solves the adaptive control on sets of complete response words and charges the least cost among maximizing policies, allowing a stop on a hopeless branch.
* [Features](features.py) independently enumerates every public history by named survivor set. It computes the 34 coordinates from complete response words, orders rounded float32 branches and masks coordinates 20 through 31 in the restricted copy. It checks the two sorted banks and both feature indices at every legal action. [Native parity](parity.py) tests both arms of the first example at each size, truncated to every smaller population from 2 to 24 rows, including constant actions.
* [Models](models.py) checks original weight digests or final log records, recreates all initializations and computes each model's logits in sequential blocks of 2,048 on one CPU thread. The main and size-transfer studies use separate seeds.
* [Replay](replay.py) checks exact maximizing sets, then carries every common priority through the tree. Each candidate is compared by simulating direct continuation. The actual policy replans after observing each answer. Every archived first action, certification count and total number of purchases must agree for both policies. The tests also traverse individual trees literally and inject a swapped pointer and an incorrect restriction.
* [Estimates](estimates.py) uses exact rational weights before converting results to floating point. Within an arm each diagnosis is equally likely. The two arms and all 720 or 5,040 priorities have equal weight. [Table checks](tables.py) compare every released row, including the pointwise percentile intervals. Only the 12 optimization seeds are resampled, sharing draws within each study.

## Limits

This verifies deployment and inference conditional on the [supplied population](../../results/namedsix/population.tsv) and checkpoints. The [population audit](../namedpopulation/) covers the search for admissible six-test pairs. This audit does not refit either study or establish outside replication. The one seven-test pair is a diagnostic and is excluded from the six-test averages. The seed intervals describe optimization variability for fixed populations.
