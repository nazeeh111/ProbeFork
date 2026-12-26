# Refit the circuit-structure study

[Design](../../experiments/structure/PROTOCOL.md) · [Training circuits](../../results/structure/data/train.jsonl.gz) · [Reconstruction](reconstruct.py) · [Comparison](__main__.py)

This is a second implementation within ProbeFork. It checks whether the saved policies and training trajectories follow from the training circuits and design. It uses NumPy and the same CPU PyTorch optimizer, differentiation engine and random number libraries as the trainer. It imports no production experiment modules and uses no diffraction outcomes. Exclusions against earlier catalogs, held-out performance and outside replication are separate questions.

## Comparison results

The [comparison receipt](receipt.json) covers 96 integrated and 96 sampled refits. All 576 fitted coefficients and the saved training arrays matched byte for byte. The two methods took 73,728 optimizer steps in total. The sampled method made 7,069,147 purchases in 2,359,296 episodes. For the 48 Fixed fits the largest absolute difference between the two clipped gradients at the first or last step was $1.366 \times 10^{-14}$. The largest observed change in $b-c$ from initialization to completion was below $2.777 \times 10^{-13}$. This agrees with the [symmetry of the training scores](../../experiments/extension/PROTOCOL.md).

To verify the archived arrays and replay sampled actions against this receipt without rerunning the optimizer, use `python -B -m tools.structurefit --fingerprints`.

## What the check does

1. [Source reconstruction](inputs.py) uses the earlier [gate evaluator](../unknownfit/circuits.py) to force the specified stuck faults and re-execute all 229,376 binary predictions. It checks the two ordered upgrades of each of 1,024 instruments against the stored columns, system identifiers and menu invariants. It checks the catalog fingerprint, seed order, seed range and within-catalog overlaps.
2. The Shuffle, IID and Fixed pools come from that reconstruction and the design's random streams. The Shuffle check counts all four pairs of setting outcomes on each test. IID changes one column in the second setting of each instrument. Fixed duplicates the first setting. Every nonempty Fixed cell must have even mass and a repeat feature of exactly one.
3. [Independent training](reconstruct.py) uses the [placement checker](../placementfit/) to intersect world sets, build the lookahead tree, initialize the scalar head, draw the schedule and fit by exact integration or sampled REINFORCE. For each of 24 seeds, all eight training conditions share system, name and action-noise draws. The archive records the noise by its SHA-256 digest.
4. [Comparison](__main__.py) requires the completed refit inventory before opening the study's saved weights. It compares all array names, shapes, scalar types and bytes. These include the four source pools, schedules, coefficients, clipped first and last gradients, per-update gradient norms, losses, rewards and all sampled actions, baselines and multipliers. Timing must be positive and may differ. [Trajectory replay](audit.py) filters 32 possible worlds by each chosen test and its reading, checks every purchase and stop, then recomputes the public reward, moving baseline and multiplier for every sampled episode. This additional check uses no training cell grid.

## Run

Use the repository's training dependencies and start in the repository root. Exact floating point comparisons can depend on numerical libraries and hardware.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.structurefit.controls work/structure-controls
python -B -m tools.structurefit.reconstruct work/structure-refits
python -B -m tools.structurefit work/structure-refits
~~~

The [controls](controls.py) command needs a fresh scratch directory name. It retains eight short fits from seed 27101. It checks permutation direction by repacking individual bits, exercises simultaneous and repeated IID redraws, and verifies the seed's integer and Gumbel draws against raw PCG64 words. It computes first losses by forward probability propagation in NumPy. The sampled loss holds the purchased actions fixed. Central differences at step size 5 × 10⁻⁸ check all three clipped gradient coordinates. It also tests reloading a fit and detecting 40 deliberate changes. Add `--earlier` to use the earlier training circuits for development.

The reconstruction accepts a fresh or partially completed scratch directory. Each complete record is linked into place once. Restart with the same command after an interruption. The loader checks the input catalog, independent code, numeric versions, schedule and each existing record before reuse. `complete.json` binds all 192 refits. To use a different copy of the training catalog, supply `--train path/to/train.jsonl.gz`. The comparison accepts `--reference path/to/archive` and defaults to the training catalog under that archive.
