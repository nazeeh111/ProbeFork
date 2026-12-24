# Fresh-seed check of partner credit

[The confirmation plan](../../experiments/confirmation/PROTOCOL.md) fixed two questions after a [twelve-seed study](../strictcheck/README.md) found a higher direct certification rate for Paired than Together. The new experiment keeps the response tables and training settings fixed, then fits three policies on each of 64 fresh seeds. It asks whether the earlier direction repeats and whether the identity of the partner matters.

**The earlier directional effect did not replicate.** Paired reached 16.119% direct certification on the held-out population, compared with 16.268% for Together and 15.853% for Rotated. Both 97.5% intervals include zero. The [two decision rules](../../results/confirmation/tables/decision.json) therefore withhold the directional claim and the claim that partner alignment helped. These data do not establish equivalence.

| Paired minus | Mean difference | 97.5% interval | Median | Positive / tied / negative seeds |
| --- | ---: | ---: | ---: | ---: |
| Together | −0.149 | [−0.443, 0.155] | −0.252 | 26 / 0 / 38 |
| Rotated | +0.266 | [−0.108, 0.682] | +0.178 | 34 / 0 / 30 |

Differences and interval endpoints are in percentage points. The [earlier result](../strictcheck/README.md) remains a separate estimate. The analysis uses all 64 fresh runs of each method, with no replacement or pooling of seeds.

All three methods start from the same parameters within a seed and see exactly the same random draws. Together uses its own centered return. Paired subtracts half the centered return of the other arm of the same draw. Rotated keeps that subtraction but takes the opposite slot of another draw in the same update. The offset ranges from 1 through 47. If slot zero of draw 7 is paired with slot one of draw 12, the latter points back to draw 7. Repeated draws of the same apparatus remain possible.

## Reproduce the checks

From the repository root, with the `train` extra installed, run the following.

```sh
mkdir -p work
python -m tools.confirmcheck > work/confirmation-audit.json
cmp work/confirmation-audit.json tools/confirmcheck/receipt.json
python -m unittest tools.confirmcheck.test_replay
```

The command reads the [confirmation results](../../results/confirmation/), [original size-16 training library](../../results/strict/population.npz), [census](../../results/census/) and [numerical bank](../../results/models/smol-bank.npz). The [reference report](receipt.json) is used only by `cmp`. Use a compatible CPU and numerical environment for exact reproduction. The reference uses arm64, Python 3.12.13, PyTorch 2.15.0 and NumPy 2.5.5. Floating-point kernels can affect exact agreement.

Use `--cache work/my-confirmation-fits` for a long or interrupted replay. Start with a fresh directory and reuse only receipts written by your own runs. Each one refers to a completed optimizer replay, the input digests, the checker and the numerical versions. A matching local receipt skips only the optimizer for that fit. The schedules, recorded evidence, credit, subsequent deployment and statistics are checked again.

The [preflight record](../../results/confirmation/preflight/history.json) documents agreement with the Together and Paired fits at seed 1009. We separately replayed those two full optimizations against the earlier parameters and trajectories, as well as the three eight-update pilots at seed 907. The default command checks the released preflight record against the earlier study. It runs the new fits only. If you recreate the extra historical or pilot outputs, use `python -m tools.confirmcheck.fit PATH --history` or `python -m tools.confirmcheck PATH --pilot` to check them separately.

## How the evidence is checked

The fresh fits cover 7,077,888 episodes. Across 21,233,664 padded slots the policies made 21,197,623 measurements and identified 1,643,875 cases in training. For deployment the checker reconstructed 354,432 scores from the 192 fitted models and 1,846 feature vectors. The full observation map used 1,221 of those vectors. Including both classical baselines, each of direct deployment and replanning covers 155,417,280 combinations of representative arm, policy and priority. Weighting the decision trees by their branch sizes accounts for 2,626,170,240 hidden-row cases per evaluation before symmetry weights.

- [The schedule checker](streams.py) samples ranks in an expanded integer-weight table and shuffles each priority separately. The random action noise is regenerated and hashed. The checker fills both directions of each rotation and verifies every episode has exactly one reciprocal partner.
- [Training](fit.py) checks all 73,728 updates, with 96 episodes in each. It tracks the possible response words after every recorded test. An independent scorer chooses actions before a hidden word supplies the answer. It checks first gradients after clipping, actual measurements, rewards, credit, learning curves and all final parameters. CPU and wall times are compared to the logs only.
- [Deployment](deploy.py) reconstructs the float32 scores for every model and every vector in the common feature bank. It verifies each set of maximizing tests. A dynamic program over the surviving response words evaluates both direct and replanned trees with the same global priority at every purchase. Both branches contribute all their hidden rows. The checker compares the first test and final count against every archived decision.
- [Results](report.py) uses the [independent table calculations](../strictcheck/tables.py) to recover the exact ordered-pair rates. It checks all per-seed fractions, method means, measurement totals and both [planned contrasts](../../results/confirmation/tables/contrasts.csv). Counts, rational strings and hashes are compared exactly. Floating-point summaries allow absolute rounding error of `1e-14`.
- [Tests](test_replay.py) exercise every rotation offset, reject reversed and unshifted credit assignments on the recorded trajectories, corrupt a tie and a replanned outcome, and check percentile interpolation and the decision thresholds.

## What the intervals mean

The endpoint is direct certification on 195,072 ordered pairs at sizes 12, 14, 18 and 20. Each ordered pair has equal weight. Within it, both arms, all rows of a given arm and all 120 priorities are uniform. Size 16 is a separate training-distribution diagnostic. The decision requires a strictly positive lower endpoint against Together for the earlier direction to count as replicated. Both lower endpoints must be positive for evidence of alignment. The two comparisons use the same 50,000 paired resamples of 64 optimization seeds. The checker counts each seed’s multiplicity, sums integer differences over a common denominator, and interpolates the 1.25th and 98.75th percentiles. Seeds 907 and 1009 and all earlier fits are excluded.

These intervals describe variation over training seeds on a fixed, previously examined population. This is an internal replication with an independent implementation, sharing the numerical libraries and frozen bank. Generalization to new physical domains and outside replication remain separate questions.
