# Secondary replay of verdict frequencies

The [additional design](../../experiments/temperature/FREQUENCIES.md) uses the same paired draws as the [primary replay](README.md). Run this part separately from the project root.

```sh
python -m unittest -v tools.temperaturecheck.test_frequencies
python -m tools.temperaturecheck.frequencies --out work/frequency-replay
```

Within each seed, budget and arm, each policy has the same number of histories. Pooling the three policies' counts and normalizing therefore gives the arithmetic mean of their proportions. If even one policy lacks a verdict category, discard its pooled mass and normalize the remaining categories. Each conditional sum of log losses receives the common category weight divided by that policy's category count and by four for the equally weighted budget and arm combinations. A stratum with no shared support stops the replay.

The program rebuilds the class counts, weights, conditional losses and fitted grid indices for all 20,000 draws. It evaluates the three fitted scales on the original Smol trajectories. The gap is random minus entropy Brier. The change is the standardized gap minus the unadjusted gap, with a two-sided 95% linear percentile interval. Its sign measures movement in a difference of scores. It does not identify a causal mechanism or establish equivalence.

The file `frequencies.json` contains the paired point estimates and results for the three standardized fits and fixed temperature 2, including the confidence counts and bins defined in the primary replay. The seed tables include point weights, counts, grid choices, gaps and contributions to the change. Ties and minimum objective margins cover the full sample and all refits.

In all arrays, acquisition order is Smol, random, entropy. The mode axis lists unadjusted then standardized. Strata are budget three left, three right, four left and four right. Verdicts are identified, ambiguous and unresolved. The following arrays are in `samples.npz`.

| Array | Axes |
|---|---|
| `counts` | reader seed, circuit system, acquisition, stratum, verdict |
| `choices` | draw, reader seed, acquisition, mode |
| `dropped` | draw, reader seed, stratum, verdict |
| `brier` | draw, acquisition, mode |
| `gaps` | draw, mode |
| `change` | draw |

Use the same numerical tolerances as the primary replay. The first two unadjusted grid selections should match the first two primary refits in every seed and draw. Synthetic tests check this estimator against explicit repeated panels and ordinary softmax, including support loss on resampling, a complete loss of common support, repeated seeds, a block boundary and high-confidence errors at temperature 2.
