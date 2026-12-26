# Independent check of the Fixed extrapolation

[Follow-up protocol](../../experiments/extension/PROTOCOL.md) · [Input replay](systems.py) · [Fixed symmetry](heads.py) · [Decisions](decisions.py) · [Paired inference](inference.py) · [Comparison](compare.py)

The checker reads the archived coefficients and gradient logs. It shares the native device banks, the [structure checker](../structurecheck/README.md) and earlier independent physical and planning checks. It imports no experiment modules. The [independent optimizer replay](../structurefit/README.md) addresses how the original coefficients were learned. Both checks belong to this project.

## Result

The [independent record](audit.json) covers 1,244 candidate banks and all 320 accepted pairs. Every one of the 3,973,120 policy trajectories matched, along with the two parameter checks on 48 fitted and 24 starting scores, the two resampling schedules, all 20,000 draws for each contrast and all six numerical tables. The comparison used the [released records](../../results/extension) and the same frozen replay code as the initial run.

## Replay

Run from the repository root with CPython 3.12 and NumPy 2.x. Use a fresh output directory. The development tests use the earlier placement population and synthetic data.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest -v tools.extensioncheck.test_replay
python -B -m tools.extensioncheck population work/extension-check
~~~

The first stage reads no policies. It reconstructs exclusions from 55 earlier catalogs and all four training banks. It replays the consecutive candidate seeds starting at 147000000 through the last acceptance, checking every rejected bank and all 320 accepted systems. Two optical calculations check each physical bit. Direct enumeration prices each opening and verifies the conflict. The stage saves the measured tables and an input receipt.

After closing the 192 source fits, build the independent answers. Record the printed digest before comparing them with the experiment.

~~~sh
python -B -m tools.extensioncheck build work/extension-check
python -B -m tools.extensioncheck compare work/extension-check --receipt tools/extensioncheck/audit.json
~~~

The default study directory is `results/extension`. Pass `--study PATH` to each command for a different location. The comparison accepts `--receipt FILE` for a previously saved independent `audit.json`. It checks every field of both NumPy archives, all six CSV tables and the resulting conclusions. The receipt records hashes of the inputs, replay code and arrays. It also includes per-head counts, per-seed changes, first and last gradient discrepancies and changes in the difference of the two Fixed coordinates.

## What can be inferred

With $s$ worlds and $n$ names, the numerator of the inner score is

$$a + (2b+c)s - 2bn.$$

Fixed gives $s=2n$ and exposes only $a$ and $\eta=b+c$. Requiring a constant numerator as $s$ varies and preserving those coordinates imposes $2b'+c'=0$ and $b'+c'=\eta$. Subtraction gives $b'=-\eta$ and then $c'=2\eta$. This uniqueness holds within the specified scalar family under the added constraint. Fixed observations alone allow infinitely many solutions.

The projected numerator is $a+2\eta n$. A strictly positive score on one name and a nonpositive score on two names require $a+2\eta>0$ and $a+4\eta\leq0$. These imply $\eta<0$ and settle every larger name count at every multiplicity. The checker verifies all 152 possible two-setting size and name combinations per head by exact integer signs. Public identification is graded from the compatible names alone.

The checker represents the source binary64 values as exact rationals for each of the 16 Fixed cell sizes, then rounds the sum once for deployment. It reports the largest change of the actual per-world score separately. On Fixed, the repeat feature and intercept both equal one. The exact gradients of those two coefficients agree, and Adam preserves their difference in exact arithmetic when the optimizer moments start equal. The logged gradient checks cover the first and last steps. Both ordinary floating-point subtraction and exact differences of the stored coefficients are reported.

The independent search uses one copy per setting. It propagates unrounded future maxima and rounds only the current choices, using one shared priority per pair. Each of 194 heads has 20,480 trials. The comparisons use Extended minus Fixed, Circuit and Extended start in each optimizer. Each of the 20,000 draws multiplies the sampled seed and complete-instrument counts. Integer totals use denominator 491,520. The interval calculation interpolates sorted counts at $1/240$ and $239/240$ before dividing. Recorded means and endpoints allow absolute roundoff up to $2\times10^{-15}$, with identical decisions at zero and the strict Circuit tolerance boundaries of $\pm1/512$. Every bootstrap draw must match exactly. These intervals condition on the chosen training pools, accepted population, generator, supplied structure and shared priorities.
