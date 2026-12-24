# Check the two-stage experiment

From a source checkout with Python 3.11+ run the following. No solver, model weights or Python dependencies are required.

~~~sh
python -BS -m tools.calibrate
python -BS -m probefork calibrate --order 3 --trials 2 --budget 5
~~~

The first command recomputes and compares all outputs. `--out work/new-calibration` writes missing files in a new directory. Existing files must already match. `--tables-only` omits the complete tree traversals.

- [Channels](../../results/calibration/channels.json) list exact left and right masses per retained observation, in units of rows. Each column sums to the population. Signals with identical odds are grouped, and the pooled failure symbol is included when nonempty. Labels give the per-specimen budget and the optional set of preselected low flag bits. For example, `5/fixed-0` at order three takes all four high bits and flag 0.
- [Values](../../results/calibration/values.csv) cover fourteen orders, six budgets, one through three independent specimens and four information settings. The error column is the optimal probability of mistaking the instrument given balanced prior weights. The regret column is the resulting loss on an independent target. Rational fields are exact. The displayed decimal is for convenience. The program checks every threshold and the two-specimen formulas in the [paper](../../paper/calibration.tex).
- [Common trees](../../results/calibration/trees.csv) give full probability-weighted counts for both strategies on each instrument. A node records a common history and which test to purchase or whether to stop. The traversal calls the policy with no hidden name, arm or forecasts. It counts the entire compatible population on both arms at each node. Each purchases column sums actual reading counts across all names of one instrument. Divide by `rows_per_arm` for a mean. The digest covers the sequence of histories, paired counts and actions. Neither tree optimizes the secondary purchase cost.

The value computation uses the [compressed model](../../probefork/implicit.py). The [separate check](../calibrationcheck/README.md) tests the finite decision problem on explicit words. See also [the interface and assumptions](../../docs/calibration.md).
