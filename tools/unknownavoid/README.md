# Does avoiding the changed test explain the gain?

**Most of the observed aperture gap disappears when both policies lose that action.** Specimen leads Masked by 5.638 percentage points in the original run. The lead shrinks to 1.239 points when neither policy may buy the changed test. This is a post hoc comparison on the same 320 systems and 24 training seeds. It changes none of the [75 original contrasts](../../results/unknown/tables/contrasts.csv).

[Counts and intervals](records/summary.json) · [Raw trees and outcomes](records/) · [Action restriction](replay.py) · [Classical controls](classical.py)

## Intervention

Each instrument comes with two possible settings, six common tests and one test whose response can depend on the setting. Detect that test by comparing the two public prediction columns. Remove it from the legal actions at **every** purchase. Recompute the best permitted action from the original seven-test features with frozen weights, rounding and tie priority. Neural policies stop when no permitted test splits the survivors or after three purchases. Charge one per actual purchase, including failures.

This removes permission to buy the test. Its predictions remain part of the neural inputs. Before that test is bought, each ordinary outcome leaves the same $h$ names under both settings. The supplied name counts are then $h$ for Specimen and $2h-h^2/16$ for Masked. Both are determined by the surviving side sizes. The residual gap therefore cannot by itself establish an information advantage on ordinary branches. The input coordinates and trained parameters differ.

## Aperture outcomes

Success is the fraction of all worlds admitting a publicly verified specimen identity. Use is the fraction buying the changed test at any point when available. Purchases average over failures and successes.

| Method | Original success | Ordinary success | Use | Original purchases | Ordinary purchases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Specimen | 28.243% | 27.594% | 13.975% | 2.996 | 2.928 |
| Masked | 22.605% | 26.355% | 43.486% | 2.990 | 2.917 |
| Assisted | 27.950% | 27.634% | 18.919% | 2.996 | 2.929 |
| Own | 24.414% | 23.933% | 12.014% | 2.973 | 2.903 |
| Informed | 23.162% | 23.445% | 19.926% | 2.964 | 2.902 |
| Fixed triple | 22.500% | 22.461% | 2.715% | 2.806 | 2.801 |
| Receding pair | 23.535% | 23.418% | 18.145% | 2.942 | 2.899 |
| Entropy rollout | 26.494% | 28.574% | 20.957% | 2.966 | 2.951 |
| Split then fixed pair | 28.809% | 28.516% | 6.562% | 2.921 | 2.911 |
| Split and replan | 29.492% | 29.180% | 10.449% | 2.964 | 2.938 |
| Exact public planner | 32.881% | 32.266% | 6.055% | 2.758 | 2.721 |

Forbidding the purchase helps Masked by **3.750** points but costs Specimen **0.649** points. Of 245,760 paired world and seed outcomes per method, Masked gains 14,484 identifications and loses 5,269. Specimen gains 742 and loses 2,337. The gap contracts by 4.399 points, or 78.0% of the original mean difference. This ratio describes the two interventions, without attributing a causal share of training behavior.

| Descriptive aperture contrast | Difference in points | Paired 95% interval |
| --- | ---: | ---: |
| Masked, ordinary minus original | +3.750 | [2.946, 4.539] |
| Specimen, ordinary minus original | −0.649 | [−0.940, −0.385] |
| Specimen minus Masked, both ordinary | +1.239 | [0.650, 1.845] |
| Original gap minus ordinary gap | +4.399 | [3.629, 5.164] |
| Original Specimen minus ordinary Masked | +1.888 | [1.240, 2.556] |
| Specimen minus Assisted, both ordinary | −0.040 | [−0.291, 0.213] |
| Own minus Informed, both ordinary | +0.488 | [−0.963, 2.056] |
| Original Specimen minus ordinary entropy rollout | −0.331 | [−1.025, 0.364] |
| Original Specimen minus ordinary split and replan | −0.936 | [−1.543, −0.328] |

All intervals use the original 20,000 paired crossed bootstrap samples in cohort order. Whole systems and whole optimization seeds are resampled with replacement. The priority draw stays fixed. These are unadjusted, exploratory intervals. The point estimates and intervals for all five cohorts are in the linked JSON. On the phase and homometric cohorts the remaining ordinary Specimen minus Masked intervals include zero.

## How the classical policies choose

The ordinary-only versions use the six permitted columns. Every plan uses the same fixed test priority to resolve ties. Count identified worlds across the resulting cells. A nonadaptive batch skips tests that become constant.

* **Fixed** selects the highest-yield triple before buying anything.
* **Pair** buys the first test of a best fixed pair and replans after each answer. With one measurement left, maximize immediate yield.
* **Entropy rollout** evaluates each possible purchase followed by greedy balanced cuts to the deadline. Select the largest predicted yield and replan after each answer.
* **Split** tries each opening with a separate best fixed pair on each side. Follow the chosen pair on the observed side.
* **Replan** uses the same opening and second purchase as Split. After both answers, choose a best final test. This weakly improves the public success count on every system.
* **DP** maximizes public identifications and then minimizes purchases. It can submit early. Priority and greedy entropy are also archived.

## Reproduce

At the repository root with NumPy 2 and Python 3.11 or later, run

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.unknownavoid
python -B -m tools.unknownavoid.audit
~~~

The first command recomputes every decision and compares it with the bundled records. Append `--save work/another-restriction` to that command for a separate fresh directory. The second command checks all 5,963,776 restricted world trajectories by partitioning the 16 names directly. It also reconstructs four focal intervals from all 20,000 literal Cartesian products. No new systems or policy fits are needed.

Each cohort NPZ has system IDs, original priorities, changed slots and policy labels. The axes of `moves` are availability, policy, system and seven binary-heap nodes. Availability zero means original and one means ordinary-only. A node value of −1 stops. The last axes of `specimen` and `spent` index the 32 worlds in setting-major order. `used` marks purchases of the changed test in the original conditions. In the JSON, counts include individual worlds, and interval estimates are exact fractions of success probability.

The checker matches the original neural decisions against the independent [unknown-setting replay](../unknownreplay/). It checks that the first divergence of a neural path occurs only at a forbidden purchase, checks unchanged paths and tie sets, and verifies the restricted optimum and minimum cost a second way on a table with a constant replacement column. Erasure is used only for this optimization check.

## A stronger unrestricted comparison

After inspecting the ordinary-only results we also priced the original Specimen policy against **unrestricted** split and replan. Its 29.492% on apertures exceeds 28.243% by 1.249 points, with a descriptive paired 95% interval of [0.651, 1.847]. It also consumes slightly fewer readings on average. The [supplemental record](unrestricted.json) reports the opposite subtraction, Specimen minus the baseline, on all five cohorts. Run `python -B -m tools.unknownavoid.unrestricted` to reconstruct the 32 final world memberships from the actual trees and compute intervals by direct Cartesian resampling. This post hoc comparison does not change any planned endpoint.
