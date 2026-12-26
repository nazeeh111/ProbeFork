# Rebuild the placement policies from the training circuits

[Study design](../../experiments/placement/PROTOCOL.md) · [Training archive](../../results/placement/) · [Comparison](./__main__.py) · [Receipt](receipt.json)

Can the saved coefficients, policy gradients and actions be recovered from two catalogs of training circuits and the study seeds? This check reconstructs the fits in a second implementation within the project. It uses the same CPU PyTorch numerical operations, optimizer, automatic differentiation and random-number libraries. It does not import the original policy or training code. The raw circuit generation, testing of the learned strategies and any physical interpretation need separate checks.

**All 288 reconstructions matched.** The [receipt](receipt.json) covers 24 seeds per condition and 110,592 optimizer steps. The 2,472 stored arrays include 6,552 fitted coefficients, 13,104 entries from the first and last clipped gradients, and all saved per-update signals. The 216 integrated fits generated 2,654,208 expected returns, one per presented arrangement. The 72 sampled fits generated 1,769,472 episodes and 5,299,339 purchases. These measures of exposure have different meanings. This check used CPython 3.12.13, NumPy 2.5.5 and CPU PyTorch 2.15.0.

Both implementations ran concurrently on 26 December 2026. The original producer's last report was written at 06:48:55 UTC and the original pre-transfer check completed at 06:49:50 UTC. The second implementation's last training file was written at 06:50:52 UTC. We compared both the original run and the final release. Their 888 training files matched byte for byte across the two copies. The receipt records local file modification times for these observations. Such timestamps cannot establish a trusted registration date.

## Procedure

1. [Cell construction](cells.py) reads only the saved training records from [unknown](../../results/unknown/data/train.jsonl.gz) and [placement](../../results/placement/data/train.jsonl.gz). Each installation contains 16 named faults under each of two possible settings. Intersect 32-bit test masks to reconstruct all 379 possible partial reading patterns through three measurements, including empty cells. Build resolution rewards, the mask of tests that split each cell, and the two scalar features or 13 network inputs separately. Public predictions and the purchase history determine each input. The actor has no fitted labels for optimal actions.
2. [Scheduling and acquisition](fit.py) reconstruct the standard and paired draws. Within each pair of updates, Together and Apart use the same choices of instruments, names and independent action noise up to a specified permutation. The code initializes from a separate PyTorch generator, evaluates future readings by recursive maximization and computes the reward of a stochastic policy. Exact fits sum the conditional reward over the full policy. Sampled fits spend measurements on one name in both settings, using independent action draws. The assisted reward changes what earns credit at submission.
3. [Reconstruction](reconstruct.py) fits from scratch before opening any result file. The inner loop stores every loss, gradient norm and reward. It also stores the two clipped gradient vectors and, for sampled fits, every action, baseline and multiplier. Separate random streams are represented by the full integer matrices and SHA-256 digests of the float64 Gumbel matrices.
4. [Comparison](./__main__.py) · [Receipt](receipt.json) checks sets of array keys, shapes, scalar types and every byte of the tensors. It verifies fit reports, source and plan hashes, optimizer exposure and actual measurement charges. A digest per seed binds all comparisons for that seed in one short receipt. Different NPZ compression is harmless. The measured CPU and elapsed times must be positive and are excluded from equality.

## Numerical checks

The [control log](controls.txt) covers the first update in every condition at each study seed and at pilot seed 619. NumPy reproduced each objective to absolute error below $2\times10^{-12}$. The bias-corrected first Adam update, calculated directly from each clipped gradient, agreed with PyTorch to below $10^{-13}$ per coefficient. Nine changes to a reconstructed pilot record were rejected, including a one-ULP change to fitted weights and a change from positive to negative zero in stored rewards.

The gradient check initially failed at step size $10^{-6}$ in six of 925 directions. All six involved seed 26017 and the first Apart or Apart RL update. For the first arrangement of circuit *train-00004*, on the simulated branch where test 0 gives 0, the forecast for test 6 exceeds that for test 1 by only $7.37\times10^{-9}$. The perturbation flips the maximizer. Differencing across this change of plan produced an absolute derivative discrepancy as large as $9.40\times10^{-5}$. The check retains that coarse comparison and requires a strict reversal to explain every discrepancy of at least $10^{-7}$. Repeating **all** directions with a step of $5\times10^{-8}$ gave a maximum discrepancy below $6.61\times10^{-9}$. This is a local numerical check of sampled directions, with a post hoc step-size refinement. The byte comparisons below use no numerical tolerance.

## Run

From a repository checkout with the training dependencies installed, use a fresh scratch path. The first command is a numerical check of the derivatives on the eight-update pilot's first batch. The second runs it on the study's first batches as well. Neither command needs any saved model.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.placementfit.controls
python -B -m tools.placementfit.controls --all
~~~

The [controls](controls.py) evaluate terminal reward by propagating policy probabilities forward through every possible measurement history. This calculation uses NumPy and finite differences. For REINFORCE the selected actions stay fixed while differentiating the sampled log probability. Three coordinate directions check each scalar head. Four fixed dense directions check the larger network. The controls also check literal grouping of a subset of the training rows, reconstruct the random streams from PCG64 words for each requested study seed, and require nine damaged array records to fail.

To check only the published arrays against the saved per-seed fingerprints, run `python -B -m tools.placementfit --fingerprints`. This checks integrity without executing an optimizer.

For the complete optimization and comparison run

~~~sh
python -B -m tools.placementfit.reconstruct work/placement-replay
python -B -m tools.placementfit work/placement-replay
~~~

The reconstruction opens new files exclusively. To split work across processes, pass disjoint groups of integer seeds to the first command using `--seeds`. The comparison requires the entire inventory of seeds 26001 through 26024. It checks exact equality on the reference numeric stack. Other systems may change floating-point rounding.

For a small end-to-end check, supply a second fresh path for a new eight-update seed-619 run using the project trainer.

~~~sh
python -B -m experiments.placement.train work/placement-original-small --pilot
python -B -m tools.placementfit.reconstruct work/placement-replay-small --seeds 619
python -B -m tools.placementfit work/placement-replay-small --pilot --reference work/placement-original-small
~~~
