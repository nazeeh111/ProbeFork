# Independent audit of evidence credit

The [audit findings](RESULTS.md) summarize the two planned effects, the main caveats and the verification record.

This is a second implementation inside the same project. It tests the [frozen intervention](../../experiments/incentives/PROTOCOL.md), the [finite thresholds](../../paper/incentives-proof.tex) and the released trajectories. All tests are offline. Run from the repository root with Python 3.11+.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -BS -m tools.creditcheck proof panels
python -B -m tools.creditcheck training reports
python -B -m tools.creditcheck.classical
python -B -m unittest tools.creditcheck.test_audit
~~~

Training, report and classical comparisons require NumPy. The [post-design classical comparison](classical.py) is an optional separate check. To run all four independent stages together, use `python -B -m tools.creditcheck`. Each stage recomputes its part of the [audit record](receipt.json) from the source data. Use `--write` with a new filename to export the checks to a separate file. NumPy 2 and single-threaded BLAS are recommended for reproduction.

## What is verified

* **Proof.** [Finite checks](utility.py) compare all 84 published constructions. The two-step examples are enumerated directly. A separate solver over distinct words with positive multiplicities checks the lexicographic optimum after every first test in the larger cases. The proof also checks why every lower count in those frontiers is attainable. [Two additional examples](minimum.py) attain the budget threshold with the fewest possible rows. [A new pair](THRESHOLDS.md) tests what the guarantee leaves open, including on the training dimensions. [A second construction](PROFILED.md) retains the full profile of each indexed fixed design and still has critical weights three and seven. Its seven-test variant has critical weights eleven and seven.
* **Panels.** [A Gaussian-integer diffraction calculation](population.py) runs on every declared aperture and measurement. It checks the planted pairs by their full displacement multisets, recomputes each stratified outcome law, tests for intersections with the original physical systems and table fingerprints, and solves for the best adaptive and fixed counts. Entropy-greedy is replayed with index tie breaking. A separate cross-check covers the external circuit study, which was outside the original exclusion list.
* **Training.** [The independent optimizer](updates.py) starts from the pinned joint-study arrays and the matched circuit pool. Its mathematical approach follows [the earlier NumPy verification](../joint/gradients.py). It reimplements the sampling, analytical score, evidence and signed grade, five assignments, joint clipping and Adam updates. It imports no PyTorch, model implementation, experiment driver, schedule, loss or automatic differentiation. Each saved action, reading, report, reward, conclusive bit and optimization window must agree. Every signed control must additionally equal the earlier control archive. The exposure summary counts distinct systems and system-row assignments once per shared seed schedule. Report coordinates are checked both before and after the affine map. Absolute coefficient tolerance is $10^{-8}$. A separate finite difference test holds complete trajectories fixed while perturbing each of the 22 parameters.
* **Reports.** [A tree traversal](deployment.py) computes greedy actions by exact integer comparison of squared split imbalances. It includes the initial policy and every final model, checking all histories down to the submitted sets, verdicts and witnesses. Membership and affine verdict inequalities are checked at every relevant cardinality, including the first failing integer when applicable. [The score check](contrasts.py) rebuilds the seed-system means and resamples both paired axes for all 192 estimates. The bootstrap uses 10,000 draws and tolerance $2\times10^{-13}$ on probabilities and intervals. Only two planned contrasts have the stated 97.5% level. A separate post-design sensitivity check gives the range of each focal effect after dropping any one seed or any one seed and one system together. These are influence diagnostics, with no further statistical tests.

[A second accounting](transitions.py) groups the exhaustive evaluation histories by their recorded purchases and readings. It checks whether all rows following an identical transcript have the same full responses and compares the resulting outcomes with the tree replay. The switch tables in the audit record split signed-to-priority changes by whether evidence was inconclusive, unique or tied and by whether the report was valid. For the main comparison, rows denote the signed policy and columns the priority policy. The audit also gives changes by horizon and switches from priority to paired. It is possible to gain evidence on one set of cases and lose it on another. The switch tables describe realized outcomes after training. In most comparisons both the measurement and reporting weights can change.

One additional comparison holds every selected measurement fixed. In the pure evidence condition both reader parameterizations give the selector exactly the same multiplier. The optimizer audit checks each measurement, every saved selector snapshot and both histories again at deployment. The `evidence_count_to_basis` table compares count and basis reports on these same records. This equivalence is checked on the observed runs. A common gradient norm cap could couple the two parameter blocks in a different run.

A [variance example](BASELINE.md) shows why a counterpart baseline can increase the variance of the joint measurement update even when it reduces the variance of each arm. This is an exact statement about raw scores. The test suite verifies the example by rational enumeration. On the same synthetic pair the relation between the two estimators reverses when the budget changes, for all 48 final priority and paired checkpoints. Reproduce this post-design calculation with the [two conditional variance checks](BASELINE.md#enumeration).

The original [22-parameter model](../joint/PROTOCOL.md) has separate measurement and reporting weights. The availability multiplier is applied only to the ten measurement coordinates. The transformation of the seven verdict features is applied directly to the proposed set in the derivative calculation. No correctness label enters action selection. The initial Gaussian coefficients are taken from the pinned earlier run. This verifies the optimization from those coefficients, without reproducing PyTorch's initialization algorithm.

## Optional integration exercises

These three checks deliberately invoke production components. They are separate from the four independent stages. Read the [integration results](integration.json) for the exact counts and the generator version.

~~~sh
python -B -m tools.creditcheck.regenerate
python -BS -m tools.creditcheck.devices --verilog
python -BS -m tools.creditcheck.devices --profiled --verilog
python -BS -m tools.creditcheck.devices --wide --verilog
python -BS -m tools.creditcheck.api
~~~

The first reruns the original input generator for the exact scheduled seeds and compares every field of each system except its envelope identifiers. The device checks compile each of the three matched examples into five executable devices and check them with Icarus Verilog and direct optical replay. The [devices](devices.py) have physically distinct hypotheses, including members of tied classes. Moving one aperture by a period or exchanging two stripes preserves its measured field.

The [public scoring check](api.py) covers panels with one to four rows and at most three distinct columns up to permutation and independent bit inversion. It enumerates ordered transcripts, every subset of proposed rows in canonical order, all three verdicts and every in-menu or absent separator. An impossible, repeated or over-budget history should fail before any grade is issued.

To obtain the seven-test pair as a regular ProbeFork family, run

~~~sh
python -BS -m tools.creditcheck.devices --example optics > family.json
python -BS -m probefork solve family.json --budget 3
python -BS -m probefork solve family.json --budget 3 --arm right
~~~

Both optimal counts with an ideal reader are eight. On a fixed reporter that always mishandles conclusive ties, prioritizing the availability of evidence can leave zero valid certificates in one arm and four in the other. The [proof and conditions](THRESHOLDS.md) specify the independent objectives. These synthetic selector optima do not measure the trained policy's acquisition performance.
