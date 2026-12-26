# Independent replay of follow-up aggregation

[Study plan](../../experiments/pooling/PROTOCOL.md) · [Public inputs and original records](../../results/pooling/) · [Replay receipt](evidence.json)

Can a policy use its own second-decision scores to improve its first measurement? This checker reconstructs deployment for five pooling rules, two sampled-credit controls, initialization and interventions on the trained policies. It reads the public inputs and checkpoint tensors. The reconstruction does not import the environment, training code, experiment runner, PyTorch or a compiled policy evaluator.

## Run from the repository root

Use Python 3.11 or later with NumPy 2. The verified reconstruction takes about 10 MB of compressed scratch storage. The first command limits numerical libraries to one thread. The replay writes to a fresh scratch directory and leaves the archived run untouched.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.poolingreplay --save work/pooling-reconstruction
~~~

To keep reconstruction and comparison separate, choose another new directory and use the following commands.

~~~sh
python -B -m tools.poolingreplay --independent --save work/fresh-reconstruction
python -B -m tools.poolingreplay --read work/fresh-reconstruction
~~~

The first process finishes all predictions, decisions and statistical calculations before opening the study's deployment archives or tables. The second checks the local scratch digests, expands the grouped trajectories and compares them with the release. Use `--print` on the second command to emit a rebuilt receipt in place of the final byte comparison. For a clean replication, use a fresh reconstruction. A cached scratch index is a convenience and has no independent trust anchor.

For just the public geometry and exact optima, no learned parameters are needed.

~~~sh
python -B -m tools.poolingreplay.groups
~~~

## What is checked

* [Public data](inputs.py) reads the frozen seven-test support masks and two sets of single-instrument descriptions. It re-executes gate networks using seven input vectors packed into each signal. Optical tests instead sum signed complex field contributions with phases in $\{1,-1,i,-i\}$ before adding the reference and applying the comparator. It checks every response against its archived column.
* [Geometry](groups.py) checks the fixed diagnoses by name, response profiles, labeled low-order frequencies and disjoint openings. Each forced opening is solved by a recursive search over surviving names and checked against the separate count formula. For the new pairs, a test with smaller side 16 that leaves six uniquely identifiable names when removed recovers the changed slot from a single table. Relabeling and reversing test polarities must move this answer accordingly.
* [Inference](network.py) represents a potential second purchase by two unordered cells plus the corresponding cells under the other opening answer. Sorting these linked descriptions keeps the alternative scores attached to the right action. Opposite still uses the legal set of the current branch. Empty legal sets trigger the specified mean fallback. Scores are rounded to integer millionths before forming the complete sets of maximizing actions.
* [Priority replay](priority.py) verifies legality at each stage and uses a single common order throughout an episode and both arms of a pair. It drops unreachable descendants and replaces a tied last decision by its payoff only if every legal maximizer pays equally. When payoffs differ, it keeps the original tie set. These reductions permit exact expansion of every archived triple of opening, certified count and expenditure. Complete neural masks remain separately checked, including the padded slots.
* [Rates](rates.py) sum over hidden names and priority orders before weighting each record. The two seven-test conflict strata receive their actual equal mass. The previously studied named six-test supports retain their ordered-pair weights. Switching and simultaneous optimality use paired orders.
* [Uncertainty](statistics.py) regenerates bounded random indices from raw PCG64 words and checks the complete stream against the specified NumPy calls. Seed differences stay rational. Resampling uses integer sums and exact linear interpolation of the order statistics. The crossed calculation uses seed multiplicities and literal generated-panel indices, with separate panel draws for the two domains and their mechanism and structure strata. It also checks selected draws by direct Cartesian products. The [table checks](tables.py) compare exact rates and allow absolute error up to $5\times 10^{-14}$ for reported floating-point interval endpoints.
* [Independent controls](checks.py) test the unsorted scalar forward calculation, permutations, polarity changes, singleton stops, absent cells and complete tied trees. [Corruption tests](controls.py) deliberately change in-memory copies of real arrays and report rows. One simultaneously permutes priorities on both settings while retaining all average outcomes.

Before all 168 fits finished, neural checks used only the separate seed-233 pilot on training supports. The first complete reconstruction finished before this checker opened the producer’s held-out decision arrays. The implementation reuses the public-word solver, fixed-winner census, classical references and numerical primitives from the earlier [independent binding replay](../bindingreplay/). This is a separate implementation in the same project. The population generation procedure and optimizer replay are separate checks. The number of expanded priority records measures computational coverage. It does not enlarge the sample of 24 optimization seeds.

## The six planned decisions

The target is direct certification on the 192 new seven-test pairs. The shared-opening ceiling is 8.7929%. Next achieves 8.4019% and Max 8.5730%. Neither clears the shared-opening ceiling under the planned directional criterion. Max's opening with an optimal suffix reaches 8.8896%, which illustrates why the protocol specifies the three decisions together.

Each interval below is a two-sided paired percentile interval over 24 optimization seeds, with individual coverage $119/120$. All differences and endpoints are in percentage points.

| Direct comparison | Difference | Lower | Upper | Positive seeds | Lower above zero |
| --- | ---: | ---: | ---: | ---: | --- |
| Next minus shared | −0.391 | −0.955 | 0.204 | 9 | No |
| Next minus Mean | 0.562 | −0.033 | 1.158 | 16 | No |
| Next minus Eligible | 0.614 | 0.012 | 1.216 | 16 | Yes |
| Next minus Opposite | 1.236 | 0.679 | 1.847 | 23 | Yes |
| Max minus shared | −0.220 | −0.633 | 0.179 | 11 | No |
| Max minus Mean | 0.733 | 0.238 | 1.225 | 19 | Yes |

On the 256 new single instruments, the crossed 95% intervals for Next and Max relative to Mean include zero. Against one-step rollout both methods trail by more than six points in the pooled estimate. These comparisons are descriptive.

## Coverage

The 25 parts contain 940 instrument tables. The replay checks 1,351,687,680 policy, arm and priority combinations, 2,411,520 rounded opening scores and 69,941,760 sets of maximizing actions including empty and padded positions. The first count includes 30,113,280 classical records. The archive comparisons also cover 4,311 per-seed or reference rows, 263 aggregated rows, 171 seed comparisons and 12 crossed comparisons. Every directional result is checked from exact signed seed differences.

## Post-analysis check of Mean and Eligible

[Independent check](equivalence.py) · [Archive and support receipt](equivalence.json)

~~~sh
python -B -m tools.poolingreplay.equivalence
~~~

On every size-16 training table, all four possible answer pairs occur for every two distinct tests. The check covers 3,120 arms and 31,200 unordered two-test grids. Thus either answer to any first test leaves all four other tests eligible. Both averaging rules compute exactly the same mathematical function on the training support. At all 24 optimization seeds, byte comparisons also match the entire Mean and Eligible training archives and the final fitted parameters.

Deployment can remove this identity. Of the 384 new paired arms, 298 have an empty cell in at least one such grid. The two averaging rules yield different opening maximizer sets in 1,026 of 9,216 combinations of arm and training seed. Every change occurs on a menu with a missing cell. Across all four evaluation populations the later maximizing sets agree everywhere. This check was added after the main evaluation.
