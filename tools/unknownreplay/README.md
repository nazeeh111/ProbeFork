# Independent replay with an unknown instrument setting

[Study plan](../../experiments/unknown/PROTOCOL.md) · [Archived run](../../results/unknown/) · [Verification receipt](evidence.json)

A specimen can be determined even if the instrument setting is uncertain. Conversely, a single name under an assumed setting can still be unjustified by the public observations. This checker keeps those cases separate and verifies every reported decision and charge.

## Reproduce the check

Run at the repository root with Python 3.11 or newer and NumPy 2. The checker uses no PyTorch, compiled policy evaluator or environment simulator. It reads model and experiment source files only to verify their fingerprints.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.unknownreplay --save work/rebuilt-unknown
~~~

For two separate processes, choose a different fresh scratch directory. The first command reconstructs the policies, all prices and all uncertainty statistics without opening the producer’s reference values, decisions or summary tables. The second checks the reconstruction against the release.

~~~sh
python -B -m tools.unknownreplay --independent --save work/separate-unknown
python -B -m tools.unknownreplay --read work/separate-unknown
~~~

Use `--print` on the comparison step to emit a freshly computed receipt. Otherwise the checker compares the receipt byte for byte. A local scratch index provides a corruption check. Use a new directory to regenerate the evidence independently.

## Reconstruction

1. [Inputs](inputs.py) verifies the study plan and complete fit inventory before loading transfer instruments. It reconstructs CPU initialization directly from the consecutive MT19937 words used for each float64 parameter. It re-executes both physical settings with the [prior independent gate and optical arithmetic](../poolingreplay/inputs.py) and checks each public response bit.
2. [Grid](grid.py) constructs 379 evidence cells per system by intersecting the measured bits. There are 99 possible decision histories before the third answer. It computes child features from survivor counts and evaluates all three neural heads in NumPy. Every informative action tied at the legal maximum after rounding to millionths is retained. A fresh priority is sampled for each system in file order and reused across policies, settings and purchases.
3. [Pricing](pricing.py) first assigns payoffs at the 280 three-answer cells. It then solves for optimal counts, minimum costs and the public-score interval over assisted maximizers. Stopping is an explicit alternative for classical planning. Both endpoints are recomputed after restriction to minimum-cost maximizers. The known-setting ceiling gives the setting to both planner and reader. The assisted policy has no access to it when choosing tests.
4. [Evidence](evidence.py) moves all 32 worlds through the actual deployed tree. It reconstructs the public surviving set by grouping worlds that reach the same leaf. This separate check does not use the training rewards or grid transition records to grade the terminal transcript. It also recounts the uses of the changed slot, including uses after the opening.
5. [Uncertainty](statistics.py) reduces over all worlds within each system. It reconstructs the bounded bootstrap indices from raw PCG64 words and checks them against the prescribed NumPy calls. Each crossed draw uses the same sampled seeds and systems on both sides. Integer sums and rational interpolation determine the interval endpoints and decisions. Absolute discrepancies above $5\times10^{-14}$ in rendered intervals are rejected.
6. [Checks](checks.py) exercises common row permutations, exchange of settings and independent row relabeling for the masked input. It also checks test permutations and polarity changes, compares a scalar evaluation of each head, traces individual names, and deliberately corrupts actual result arrays and statistics in memory. On the first system of each cohort it retains all attainable combinations of the three scores and the total expenditure to verify the optimal prices and tie ranges a second way.

The independent reconstruction and comparisons are performed within the same project. The optimizer refits and separate classical audit are distinct checks. The 24 optimization seeds and whole generated systems are the sampling units for the crossed analysis. A single priority draw per system does not integrate over all possible priority permutations.

## Exhaustive cost check

The optional command repeats the attainable-tuple test on all 832 systems. This wider check was added after the primary reconstruction. It enumerates all combinations of assisted successes, public specimen successes, complete-class successes and purchases attainable by deterministic trees, including immediate stops. Trees that produce an identical tuple are represented once. The test compares this set with the archived optima, both ends of the assisted ranges and the known-setting result.

~~~sh
python -B -m tools.unknownreplay.all_prices
~~~

## How to read the scores

Write $S$ for the complete surviving set of setting and specimen pairs. **Specimen** requires one distinct specimen in $S$. **Assisted** requires that the true setting has exactly one surviving specimen. **Joint** requires that all worlds in $S$ have one full response word. A joint success with multiple worlds verifies an irreducible class. It need not resolve the specimen.

A nominal assumption can be inconsistent, inconclusive, conclusive and publicly supported, unsupported but fortunate, or false. The last two categories are both unjustified. The assumed-claim, unsupported and false-name frequencies each average the two assumptions over the 32 worlds of every system. Their denominator is 64 per system, including cases with no claim. Costs average actual purchases over all 32 worlds, including unsuccessful paths. Yield per test divides the total public successes by total purchases.

For assisted-optimal trees, the high endpoint is the most favorable public specimen score compatible with maximizing the assisted score. A public optimum strictly above this endpoint is incompatible with every assisted maximizer. Comparing the public optimum to the high endpoint at minimum cost tests the additional effect of optimizing expenditure.

## Reconstructed primary results

The aperture population contains 320 systems. The trained Specimen policy certifies the specimen on 28.2434% of worlds and uses 2.9964 measurements per world on average. The four planned contrasts use paired, crossed 98.75% percentile intervals over 24 training seeds and 320 whole systems. Differences and endpoints are in percentage points.

| Public specimen comparison | Difference | Lower | Upper | Positive seeds | Tied seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Specimen minus Assisted | 0.294 | −0.058 | 0.666 | 20 | 1 |
| Own minus Informed | 1.252 | −0.562 | 3.194 | 17 | 0 |
| Specimen minus Joint | 14.661 | 13.484 | 15.846 | 24 | 0 |
| Specimen minus Masked | 5.638 | 4.553 | 6.738 | 24 | 0 |

The lower endpoint is positive only for the comparisons with Joint and Masked. The two comparisons between public and informed credit include zero.

The optimal public specimen rate is 32.8809%. The most favorable assisted maximizer attains 30.8496% public specimen identification, or 30.0879% after restricting to the cheapest assisted maximizers. In 75 systems even the most favorable assisted maximizer cannot reach the public optimum. Restricting to minimum cost raises that count to 91.

Using the trained Specimen policy’s actual transcripts, an assumed setting would license a single name on 28.1352% of the world and assumption combinations. Unsupported claims account for 1.9301% of all combinations, or 6.8602% of positive name claims. The unsupported claims split into 0.9585 percentage points with the correct name and 0.9717 points with a false name. These figures concern a hypothetical reader who assumes one setting. The actual public reader uses the entire survivor set.

## Scope

The full replay covers 832 systems, 225 policies or controls per system, 5,990,400 terminal world records and 17,791,488 neural maximizing sets including inactive cells. It checks all five cohorts, 1,125 individual or reference rows, 90 summary rows, 75 crossed comparisons, 168 training exposure records and all reported price bounds. Neural development checks used only the seed-257 pilot on training systems. The full reconstruction was performed after all fits finished and before comparing any held-out policy outputs.
