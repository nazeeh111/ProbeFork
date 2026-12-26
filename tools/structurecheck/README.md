# Independent check of training structure and optical transfer

[Protocol](../../experiments/structure/PROTOCOL.md) · [Frozen source hashes](frozen.json) · [Device reconstruction](systems.py) · [Decision replay](decisions.py) · [Paired inference](inference.py)

The checker separates sample selection, policy deployment and comparison with the experiment. It shares the native circuit and optical bank generators and uses earlier independent checks of [placement](../placementcheck/README.md) and [duplicate labels](../refinecheck/README.md). It imports no experiment code. It takes the fitted coefficients as inputs. A separate check is needed for the optimization history.

## Reproduce

Use CPython 3.12 and NumPy 2.x from the repository root. Use one numerical thread. Start with a fresh output directory. The tests use earlier released systems and synthetic data.

~~~sh
python -m unittest -v tools.structurecheck.test_replay
python -m tools.structurecheck population work/structure-check
~~~

The population check loads no parameters or deployment results. It writes recovered optical readings and a receipt linking them to the inputs. Run the next step only after all 192 fits are final.

~~~sh
python -m tools.structurecheck build work/structure-check
~~~

The build computes both deployments and the bootstrap from scratch. It writes two deployment archives, a bootstrap archive and an independent `audit.json`. Record its digest before consulting the experiment's estimates.

~~~sh
python -m tools.structurecheck.release work/structure-check
~~~

Use `--study PATH` to locate the structure results and `--temperature PATH` to select the earlier calibration study for population generation. The release comparison checks the [recorded receipt](audit.json) by default. Use `--receipt FILE` for a different saved independent receipt.

**Comparison history.** The first frozen comparison stopped at the field inventory. Its solver had generated ten arrays per deployment. The study archives also save the assembled weights, the optimal count conditional on the chosen opening, and a base-eight encoding of each individual purchase history. The [release comparison](release.py) adds those three checks after replay. It recovers the weights from the independently assembled roster, indexes independent forced values, and walks every world forward through the independent trees. It rejects unexpected fields. The original frozen source, measurements, trees and bootstrap draws were retained. The final comparison matched 13 fields for each of the two 4,464,640-trajectory deployments and all five inference arrays under the stated tolerances. The receipt was recorded before the first comparison.

## What the checks establish

1. Rebuild two exclusion sets from 53 earlier catalogs. Each system key covers the apparatus and unordered specimens. Each menu key covers the width and sorted lists of Hamming distances between response words. Regenerate the circuit menus and both upgrades in order. Evaluate every gate under the specified stuck faults. Reconstruct Shuffle, IID and Fixed directly from the measured responses and specified random streams. Include menu signatures of all four pools when screening the apertures.
2. Replay every aperture bank including the candidates and skipped seeds. For each accepted pair, compare a complex field sum with an integer expansion in pair displacements. Check physical columns, the two swapped pairs of names, response multiplicities and the common control. Price all seven first tests per arrangement by enumeration and by a separate recursion over survivor sets. The shared-opening bound and unrestricted optimum count solved worlds out of 20,480.
3. Recover all 24 initial scalar heads from the CPU random stream and read 192 fitted heads. Add the hand and flat rules for a total of 218 policies per representation. Recover a single priority permutation for both arrangements of each pair. Propagate unrounded child maxima and round only at the current decision. Trace every physical world through the resulting trees. Check the selected actions, costs, exact live sets, public successes and positive score signs. A public proof requires exactly one surviving name. Exact integer ratios test the separate sign condition for two and four compatible settings.
4. Derive differences at the world level. Form the interaction as the two-copy IID difference minus its one-copy value. Preserve changes of magnitude two in the histograms. Within each seed, a gained or lost pair has a strictly positive or negative net change across 64 worlds. Opposite changes can cancel. Both counts of affected worlds and individual gain or loss magnitudes remain available.
5. Recreate all 20,000 draws by multiplying counts of selected seeds by counts of selected pairs. Integer totals are exact before division by 491,520. Interpolate sorted draws at fractions 1/320 and 319/320. Require exact trajectories, counts, effects, sampled indices and draws. Allow absolute error up to 2 × 10⁻¹⁵ for interval endpoints, with identical zero-exclusion and tolerance decisions. The independent tolerance check includes the boundaries. The study uses strict inequalities. No reported endpoint is on the boundary and both conventions give the same decisions. Only one-copy contrasts are checked.

For Fixed, each nonempty cell has twice as many worlds as names. The two hand-written rules therefore share the inner score `3/(2n) - 1` at every hypothetical cell with `n` names. The checker evaluates all sixteen possible values as rational numbers. Their equality on Fixed alone gives no guarantee for optical cells in which a name loses one setting.

## Receipt order and interpretation

Per-head arrays follow Plan then Sample, each in Circuit, Shuffle, IID and Fixed order with seeds 27101 through 27124 increasing fastest. The initial heads follow, then hand and flat. Per-seed effects in `contrasts` are signed counts out of 20,480. The pooled estimates and endpoints are probabilities. Switch counts use 320 paired instruments per head. Repeating a setting supplies no additional observations or independent trials.

The intervals condition on the realized pools, priorities and selected aperture population. They cannot establish effects on unscreened instruments or uncertainty from drawing new training pools.
