# Independent replay of policy-dependent calibration

This implementation starts from the [frozen design](../../experiments/temperature/PROTOCOL.md), the seed roster, the original reader temperatures, six catalogs, six archives of terminal predictions and the four matrices of bootstrap indices. It imports only NumPy and the Python standard library. It does not load the study's temperature estimates, labels as scoring inputs, confidence bins or reported effects. It reconstructs the correct verdicts and checks the archived labels for agreement.

Run from the project root with Python 3.11+ and NumPy 2.x. Choose a new output directory on each run.

```sh
python -m unittest -v tools.temperaturecheck.test_replay
python -m tools.temperaturecheck --out work/temperature-replay
```

## What the replay checks

1. For every hidden row, intersect the sets of rows that give its observed answers. Check informative actions, legal stopping, charges and agreement of actions within each observed branch. Compare all survivors with the full seven-bit response class. A singleton is identified, a complete larger class is ambiguous and every other case remains unresolved. An accepted report also needs exact membership and, for an unresolved verdict, a separating test.
2. Promote the archived logits to float64. Rotate the largest to the first position, preserving the relative positions of the true label and the other logits. For gaps (x,y) below the maximum and true-class gap (d), use `log1p(exp(-x/T) + exp(-y/T)) + d/T` for log loss. Compute the sum of the three squared probability errors directly. The smallest index wins an exact tie, both for the verdict and for the 81 temperatures. Check invariance of verdicts at every deployed scale.
3. Fit 96 temperatures, one per reader, calibration policy and domain. Use 64 histories per instrument and all 128 instruments per fit. Evaluate all eight fits, the original scale, 1 and 1.5 under every deployment policy on each of the four test cohorts.
4. Generate the four index matrices independently and compare their integer values, type, order and dimensions to the archive. Use the archived indices to weight whole systems and seeds. For every draw and every seed, recompute the three grid minima required for the four primary contrasts. Each policy and scale shares the sampled target systems. Repeated reader seeds retain their multiplicities. Two-sided linear percentile limits use probabilities 1/160 and 159/160. A second calculation conditions on the original point fits to isolate the effect of ignoring calibration uncertainty. Only the refitted calculation enters the primary decision.

This checks inference conditional on the recorded logits, membership proposals, separators and public response tables. It cannot establish the physical predictions, model weights, acquisition algorithm or original data-generation order from scratch. The twelve reader and selector training seeds share training pools.

## Reading the output

* `replay.json` gives the SHA-256 digests of the inputs, source and other outputs, the fits with margins to the next candidate, seed effects, pooled effects and intervals. `fixed_minus_matched` is Brier at 1.5 minus Brier at the matched circuit scale on Smol's primary optical histories. A negative number favors 1.5.
* `samples.npz` contains `refitted` and `conditional` float64 arrays of shape (20000, 4) in protocol order. `choices` has shape (20000, 12, 3) with zero-based grid indices for circuit/Smol, circuit/random and optical/random fits in that order. All twelve entries are computed even when the sampled seed weight is zero.
* `metrics.jsonl` contains 2,288 rows for the four test cohorts, four deployment policies, eleven scale rules and thirteen summaries per combination. A null seed pools the twelve runs. `n` counts histories for the row. The primary pooled denominator per policy and scale is 245,760. The same histories recur under different scales. Each of the ten ascending confidence bins has a count, number of correct verdicts and sum of maximum probabilities. Internal boundaries enter the upper bin. The final bin includes 1. Pooled ECE is the sum of absolute differences between correct counts and probability sums divided by the total number of histories.

| Count | Event | Denominator for a conditional rate |
|---|---|---|
| `unsupported_verdict` | A positive verdict with the wrong class, including a singleton/class mix-up | `positive` |
| `overclaim` | A positive verdict when the evidence remains unresolved | `positive` |
| `invalid_positive` | Any rejected positive report, including a membership error | `positive` |
| `missed_positive` | An unresolved verdict on conclusive evidence | `warranted` |
| `lost_certificate` | A rejected report on conclusive evidence | `warranted` |
| `wrong_set` | Membership differs from the reconstructed survivor mask | `n` |
| `errors` | Wrong three-way verdict | `n` |

The prefix `confident_` intersects the event with maximum probability at least 0.95. Use `confident` for the total at that cutoff and `confident_positive` for its positive subset. `confident_refusal` includes warranted refusals. `confident_missed_positive` isolates the mistaken ones. The first two positive-error definitions differ when the reader confuses identification with ambiguity. Recompute from the logits for any cutoff inside a bin.

## Comparison rules

Require exact agreement of indices, counts, denominators, grid choices and directions. For temperatures allow absolute error up to 2e-14, for means, interval endpoints and individual contrast draws up to 2e-12. Compare probability sums with absolute tolerance 2e-12 times the larger of one and the bin count. These allowances cover float64 operation order. Byte digests identify a particular run. Compression and library versions can affect file bytes.

Review any discrete discrepancy, including a tie or bin change even if every aggregate lies within tolerance. The receipt records exact ties and margins of at most 1e-12 in the refits. Metric rows record raw verdict ties and proximity within 1e-12 of confidence boundaries. The synthetic tests cover malformed records, invalid proofs, arm ordering, threshold inclusion, exact ties, underflow, pooled ECE and interval interpolation. A separate small calculation expands repeated systems and reader seeds literally, evaluates all 81 temperatures from ordinary softmax probabilities and checks each weighted contrast against that result.

## Archive comparison

Both numerical replays ran before the production estimates were read. Their local copies of the raw inputs matched the [release](../../results/temperature) byte for byte. Only the index arrays were decoded from the bootstrap archive at that stage. The comparison program then read the estimates and all six published tables.

After the primary commands above, run the [secondary replay](FREQUENCIES.md) and comparison from the repository root.

```sh
python -m unittest -v tools.temperaturecheck.test_frequencies tools.temperaturecheck.test_compare
python -m tools.temperaturecheck.frequencies --out work/frequency-replay
python -m tools.temperaturecheck.compare work/temperature-replay work/frequency-replay
```

The [comparison receipt](comparison.json) records agreement on all 96 scales, 995,328 per-system log losses, 4,103 CSV rows, 80,000 primary contrast values and both secondary gaps and their change in every draw. All grid indices and counts matched exactly. The two replays shared 480,000 unadjusted circuit refits. The archive supplies those indices directly. For the other 240,000 optical refits we derived the choices from the released per-system losses and verified draws.

The largest absolute errors were 6.11 × 10⁻¹⁶ for primary draws and 7.77 × 10⁻¹⁶ for secondary gaps and changes. Dividing each confidence sum difference by the corresponding bin count gave a maximum of 5.56 × 10⁻¹⁴ per history. All cutoff counts, bin counts and interval directions agreed. Two optical fits reached the upper grid limit of 4, both for reader 163 under entropy and rollout. None of the primary refits reached a boundary.

On the 245,760 primary histories, the 47 unsupported positive verdicts included 29 claims on unresolved evidence and 18 incorrect positive types. At temperature 2, 49,760 verdicts reached 95% confidence. All 893 errors among them were mistaken refusals. Temperature left every verdict and acceptance decision unchanged.

In the receipt, effect arrays list the estimate, lower limit and upper limit. The two aggregate SHA-256 values hash compact, sorted JSON maps from filenames to file digests for the eight frozen Python files and the union of both replays’ inputs.
