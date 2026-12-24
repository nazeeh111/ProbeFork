# One-error coverage in Lean

[CheckTolerance.lean](CheckTolerance.lean) imports the results and applies them at explicit types. Run `sh formal/check.sh` at the repository root as described in the [verification guide](README.md). The mathematical statement and construction are in the [one-error note](../docs/tolerance.md).

## Statements and units

Write `k` for the matched order and `q = k+1` for the budget. At width `q+1`, [Setting.Valid](OptimalGap.lean) requires two tables on the same rows, distinct response words in each arm, a single changed coordinate, a doubleton before the upgrade, equal labeled counts through order `k` and equal indexed profiles on every subset. Both old profiles must contain a doubleton. This expresses strict refinement since the new coordinate is binary and the complete support has no repetitions.

[Greatest](OptimalGap.lean) compares gaps across tables, including different population sizes. In `Greatest k 1 0 n g`, the greatest clean gap is `G_q = g/n`. Here `n` is the number of rows of an attaining pair and `g` is its absolute difference in optimal clean counts. [greatest_clean](GreatestGap.lean) proves existence for every `k ≥ 3`. The proof bounds all denominators by the size of the full cube and uses a common multiple to order the finitely many possible scores.

| Claim | Declaration |
| --- | --- |
| No gap at width at most `k+1`, even for arbitrary budgets | [`narrow_equal`](ErrorNarrow.lean) |
| At width `k+2`, every `k ≥ 3` admits a gap of at least `1/8` | [`one_error_width`](ErrorThreshold.lean) |
| `(q+3)g ≤ (q−1)n` | [`matched_clean_bound`](ErrorMatch.lean), [`Realized.bound`](OptimalGap.lean) |
| Uniformly located error, including endpoint probabilities | [`Greatest.attenuation`](OptimalGap.lean), [`Greatest.weights`](ErrorWeights.lean) |
| `4/(q+3) ≤ 1−G_q ≤ 10/q` whenever `q ≥ 2^26` | [`Greatest.reciprocal`](ErrorLimit.lean) |
| `4−12/d ≤ q(1−G_q) ≤ 4+1/d` for `q = 2^d`, `d ≥ 26` | [`Greatest.dyadic`](ErrorLimit.lean) |
| For any positive integer `r`, eventually `abs(q(1−G_q)−4) ≤ 1/r`, **assuming efficient cube coverings** | [`leading_constant`](ErrorLimit.lean) |

The last row is conditional. [EfficientCovering](CoverInput.lean) states that for every positive integer `r`, all sufficiently large `k` have a dominating set of the binary `k`-cube with `r(k+1)t ≤ (r+1)2^k`, where `t` is its size. The external covering result cited in the [one-error note](../docs/tolerance.md#the-leading-constant-at-all-widths) supplies that input. Lean checks the implication with this proposition as an argument. The preceding rows have no such dependency. The numerical thresholds in the finite estimates are sufficient.

## Soundness and optimization

A support is a predicate on the binary cube indexed by the menu. [ErrorCells.lean](ErrorCells.lean) and [ErrorMatch.lean](ErrorMatch.lean) connect supports and projected-word counts to the original [law and profile definitions](Decision.lean).

[`Issued S t z x`](ErrorTree.lean) means that `x` is the unique supported word differing from the received answers `z` at most once along the realized trace of tree `t`. The same deterministic, single-use `Tree` and `Fits` definitions apply as in the noiseless problem. The set of possible explanations includes all one-error possibilities at every evaluation weight. A clean certificate may still have to rule out a noisy explanation. Early stopping is allowed. For an arbitrary successful short trace, `Issued.extend` fills the unmeasured positions with true bits to obtain an admissible longer record. This preserves feasibility as well as uniqueness.

[`Exact xs S q a`](ErrorScore.lean) proves two upper bounds and simultaneous attainment by a legal tree. At most `a` clean rows succeed. Counting all pairs of a row and a single flipped coordinate, at most `a` of these pairs succeed. Each coordinate is a possible location, including any unpurchased one.

With clean weight `p` and weight `r` per possible flip, a pair with clean gap `g/n` has optimal weighted gap

```text
(p+r) g / ((p+(q+1)r) n).
```

Setting `p = (q+1)(d−e)` and `r = e` gives the multiplier `1−(e/d)q/(q+1)` for `0 ≤ e ≤ d`, `d > 0`. [ErrorWeights.lean](ErrorWeights.lean) also proves the cross-multiplied statement for arbitrary nonnegative weights in a linearly ordered additive group. An identical-support pair has zero gap for every weight. Simultaneous attainment of the two count bounds is used only for distinct supports.

## Why there are two forms

The reduction in [SupportDifference.lean](SupportDifference.lean) and [FlagForms.lean](FlagForms.lean) works directly with squares. Let `D` be the difference between support indicators. Fixing all but two coordinates gives a square on which `D` sums to zero. If the endpoints of an edge both have value zero, then parallel edges everywhere have opposite endpoint values. At a zero arising from an old tie, two nonzero neighbors must have opposite signs, leaving at most two exceptional directions. The old projection rules out the changed bit as an exceptional direction.

* For one flag, the active face alternates along every regular edge. [OneFlag.lean](OneFlag.lean) and [FlagPolicy.lean](FlagPolicy.lean) prove that reading every regular bit attains all eligible successes. The optimal count is `R−t−y`, where `R=2^(q−1)`, `t` is the number of doubletons on the regular projection and `y` counts additional active words blocked by common neighbors. [FlagCounts.lean](FlagCounts.lean) proves equality of the two oriented edge counts separately for each regular direction. [SingleBound.lean](SingleBound.lean) derives the finite inequality. Under domination, `Face.no_record` excludes every possible successful record in the dominated arm.
* For two flags, [TwoFlags.lean](TwoFlags.lean) excludes omissions of regular bits. [TwoEligibility.lean](TwoEligibility.lean) exchanges the flags to give a bijection of viable rows. [TwoPlans.lean](TwoPlans.lean) builds a legal attaining tree that reads the regular coordinates before selecting a flag. Both optima agree.

## Witnesses

[FlagProfiles.lean](FlagProfiles.lean) and [FlagAlignment.lean](FlagAlignment.lean) produce the full noiseless matching properties on actual aligned tables. [MaskDesign.lean](MaskDesign.lean) removes the flag and the changed parity bit to describe the common face by two masks on the prefix cube. [MaskFamily.lean](MaskFamily.lean) derives exact clean counts and a criterion excluding every possible record in arm B.

The masks in [ToleranceExamples.lean](ToleranceExamples.lean) use the first prefix bit as the least significant bit. They specify the following instances of [the generator](../probefork/tolerance.py).

| Purchases | Even mask | Odd mask | Rows | A | B | No possible record in B |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 129 | 9 | 12 | 2 | 0 | Yes |
| 5 | 6160 | 22 | 22 | 5 | 1 | No |
| 5 | 1680 | 23 | 24 | 4 | 0 | Yes |
| 4 | 129 | 17 | 12 | 1 | 0 | Yes |
| 5 | 40965 | 4369 | 24 | 3 | 0 | Yes |

The proofs establish these pairs' values. The finite search counts and maximality claims in the [independent enumeration](../tools/boundary/README.md) are outside Lean.

For the scalable family, let `d` be the number of blocks and `2h+1` their common odd length. The manuscript denotes this length by `h`. [ErrorFamily.lean](ErrorFamily.lean) constructs witnesses for every `k ≥ 1` with `2^d ≤ k+1` and `d(2h+1)+d ≤ k`. It proves the following integer identities for neighborhood size `N` and clean successes `s` in A, with zero possible records in B.

```text
2^(2h) N = (2^(2h) + d binomial(2h+1,h+1)) 2^(k−d)
2^d s    = (2^d−1) (2^k−N)
rows     = 2^k + 2 × 2^(k−d)
```

[LabelChoice.lean](LabelChoice.lean) and [Selectors.lean](Selectors.lean) construct the dominating mask by assigning all required labels. [Majority.lean](Majority.lean), [Blocks.lean](Blocks.lean) and [MajorityMasks.lean](MajorityMasks.lean) count the other mask, its neighborhood and its intersection with the first. [BinomialBound.lean](BinomialBound.lean) and [ErrorRate.lean](ErrorRate.lean) supply the unconditional finite estimates. For example, `example_thirty_two` checks 1,812,201,472 clean successes out of 2,281,701,376 rows in A at 32 purchases without materializing the rows.

The conditional argument uses [MajorityClasses.lean](MajorityClasses.lean) and [ClassSelection.lean](ClassSelection.lean) to build an equally sized second mask from an arbitrary dominating first mask. [CoverTransfer.lean](CoverTransfer.lean) and [CoverRate.lean](CoverRate.lean) give a finite implication at each length. For convenience the proof uses `2(floor(log₂ q)+1)` majority blocks and retains a chosen member of the first mask to guarantee an old tie. The [published argument](../docs/tolerance.md) uses a slightly different choice of block count and anchor. The code in this directory verifies mathematical statements and does not certify execution of the Python or C++ implementations.
