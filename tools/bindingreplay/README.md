# Independent deployment replay

[Study plan](../../experiments/binding/PROTOCOL.md) · [Study archive](../../results/binding/) · [Replay receipt](evidence.json)

The checker needs Python 3.11 or newer, NumPy and about 1 GB of free scratch space. It runs on one CPU. From the repository root, choose a fresh scratch directory.

~~~sh
python -B -m tools.bindingreplay --save work/independent-deployment
~~~

To separate reconstruction from comparison, use a different fresh path and run the two phases individually.

~~~sh
python -B -m tools.bindingreplay --independent --save work/other-replay
python -B -m tools.bindingreplay --read work/other-replay
~~~

The first phase reads only the study plan, the pinned support records, the archived model tensors and their fit reports. It derives scores, decisions, rates and intervals before accessing the producer’s decisions or tables. The second verifies the scratch inventory and its digests, compares every record with the archive, exercises the negative controls and checks the bundled receipt byte for byte. Use `--print` to emit the rebuilt receipt in place of that final byte comparison. Supply a positional directory to verify a separate study archive.

Use `--save` for a clean replication. A cached `--read` is convenient for testing the comparisons against the same reconstructions. The scratch inventory is local and has no independent trust anchor.

## What the checker reconstructs

* [Population](population.py) decodes response words directly from the two compressed tables and the separately published column masks for the seven-test example. It checks each full support and its ordered-pair weight under signed permutations, including instrument exchange. Five-test records can share an orbit.
* [Geometry](geometry.py) solves every forced opening directly over surviving words. Separately it intersects the sets of winners of fixed triples with each answer cell. The resulting analytic policy must match both certified counts and purchase costs. Run `python -B -m tools.bindingreplay.geometry` to check the public geometry without models.
* [Inference](inference.py) evaluates the archived tensors in NumPy using sorted integer descriptors, without importing the environment, experiment code or PyTorch. It compares micro-unit scores and complete maximizing sets, including ties and terminal masks.
* [Policies](baselines.py) and [replay](trees.py) share a single ranking of tests across the entire tree and the two arms. The replay groups names with identical partial responses and charges every live name at every informative purchase. A fixed triple can skip a conditionally constant measurement. The cost tiebreak can therefore change the optimal fixed opening even when the maximum fixed yield agrees.
* [Metrics](metrics.py) reduces over the uniform priority orders, names and arms before weighting representatives. The resulting rates are rational. The code reconstructs the paired draw matrix from raw PCG64 words, verifies it against the protocol call and sorts integer resampled sums before exact interpolation. [Table checks](tables.py) compare exact ratios and accept absolute error up to 2 × 10⁻¹⁵ for rendered bootstrap summaries. Optimization seeds supply the uncertainty units.
* [Symmetry checks](symmetry.py) reorder the names, permute tests and reverse selected outcomes on a representative of each size. A second, literal evaluator traces individual hidden names on selected trees. Small supports with four binary tests provide exhaustive checks of early stops and continuation costs.
* [Negative controls](controls.py) alter in-memory copies of real archives. They include a change of cell counts preserving both margins and a reordering of priority rows that leaves published averages unchanged.

## Replayed outcomes

Across 11 sizes the full run checks 304,051,200 policy, arm and priority combinations. It compares 45,026,784 integer logits and 77,041,344 masks of maximizing actions. The totals include padded history slots and compressed final-score tables. They count array entries. They do not increase the number of independent training seeds. The public JSON export must carry all 540 parameters of Joint seed 23101.

| Direct certification | Six tests | Five-test size holdouts |
| --- | ---: | ---: |
| Exact adaptive | 10.8542% | 22.1938% |
| Best shared opening | 9.1284% | 19.3274% |
| One-step rollout | 10.0024% | 18.7044% |
| Joint | 8.6656% | 18.5125% |
| Marginal | 6.5566% | 18.2099% |
| Total | 6.0557% | 15.9422% |
| Untrained Joint | 4.2287% | 11.7636% |

On six tests, Joint trails the best shared opening by 0.463 percentage points. The paired 98.75% interval for Joint minus shared is −0.891 to −0.118 points. Five of sixteen Joint seeds exceed that ceiling. The directional comparison fails. The planned contrasts against Marginal, Total and initialization all have positive lower endpoints. The descriptive paired 95% interval for Partner minus Sampled spans zero.

## Additional information bounds

[Sharp opening ceilings](PROJECTION.md) gives the strongest success rate possible with a single opening view and exact continuations. This separate, post-protocol calculation uses the public supports alone. The commands verify the [exact ceiling receipt](ceilings.json) and a [single integer score table](branch.json) attaining those ceilings across all three views and all sizes.

~~~sh
python -B -m tools.bindingreplay.projection
python -B -m tools.bindingreplay.additive
~~~

## Scope

The checker evaluates the released checkpoints. It verifies the training log summaries used in the tables and leaves the independent optimization replay to [the fitting audit](../bindingfit/). The input supports, study design and archived weights are shared with the producer. This is a separate implementation in the same project. It supplies a test of reproducibility, with no external replication or blinded evaluation implied.
