# What transferred, and where the proof failed

A learned selector beat its own initialization on five externally authored circuit designs. It fell short of entropy rollout on both tasks. Its advantage over compute-matched conventional training was inconclusive. The largest change came from **which explanations a certificate must rule out**, even with the same hardware, purchased tests and hidden truth.

This is an exploratory extension of the main study. The [protocol](PROTOCOL.md) followed a feasibility pilot and preceded policy scoring here. The [late-detector argument](DEFER.md), [two-pin census](READOUT.md), subgroup analyses and [adversarial deployment](SHIFT.md) are follow-ups. No system was selected using a policy score.

## What was evaluated

The five [pinned designs](SOURCES.md) have 523 named signal sites and 938 distinct full response functions summed over designs. First collapse physical aliases by their complete answers on all inputs. Each draw then contains the healthy function and 15 distinct detectable faults. It shares no sorted row-distance invariant with the original sixteen dataset archives or a previously admitted system. This screens response-table isomorphisms. It does not establish independent hardware lineages.

Per design we accepted 64 ordinary single-pin panels and 32 matched parity systems with two scored arms each. The encoder required 171 parity attempts to obtain its 32 matches. One ordinary exact-adder system was rejected on an invariant collision. All other strata filled on first draws. Matching on unmodified single-pin readings had failed in pilot draws of both adders and the encoder. Parity and ordinary scores describe different menu distributions. Their difference cannot isolate a training or testing effect.

There are 480 systems, 640 scored menus and 1,280 menu-budget combinations. The 167 policy and seed entries generated **3,420,160 trajectories** and **11,103,637 purchases**. A second grouping of reachable states reproduced all 1,474,560 direct numerical paths without an action difference. The [public API replay](portable.py) regenerated all 480 systems from their accepted seeds. The dependency-free seed-101 selector matched all 20,480 of its archived paths, and its scalar guard matched all 1,018 rival prefixes. [Hardware checks](EQUIVALENCE.md) also included 652,346 extra forced words for the expanded fault sets and 6,432 for the detector audit.

## Frozen policies on the declared library

Success includes a correct proof of a tie. Every policy receives the exact reader. Rates average all declared truths, both scored arms where applicable, both budgets, the systems within each design and then the five designs equally. Learned rows average the same 12 [training seeds](../../experiments/PROTOCOL.md). The scorer uses simulated response tables. This study evaluates experiment selection with known hypotheses.

| Controller | Single pin | Matched parity |
|---|---:|---:|
| Initialization | 40.64% | 41.18% |
| Conventional RL, matched menus | 56.44% | 62.75% |
| Conventional RL, ordinary menus | 58.78% | 63.41% |
| Paired RL, reduced features | 56.77% | 62.70% |
| Learned grid | 57.87% | 63.89% |
| **Paired numerical selector** | **57.92%** | **63.19%** |
| Best fixed batch | 48.56% | 50.36% |
| Greedy entropy | 60.04% | 61.12% |
| EC² | 61.06% | 61.60% |
| Entropy rollout | 63.00% | 67.34% |
| Paired selector rollout | 63.29% | 68.36% |
| Four classical continuations | 63.40% | 68.73% |
| Hybrid continuations | 63.56% | 69.18% |
| Exact adaptive optimum | 63.62% | 69.35% |

[Full policies](evidence/policies.csv) · [Individual seeds](evidence/seeds.csv) · [Paired contrasts](evidence/contrasts.csv)

Differences below use percentage points. Intervals are descriptive, pointwise 95% percentiles from 10,000 resamples of paired optimization seeds with the menus, hardware and main training pool held fixed. Designs reuse logic and come from just two sources. There are no population intervals over hardware and no claim that individual trajectories are independent observations.

| Paired selector minus | Single pin | Matched parity |
|---|---:|---:|
| Initialization | +17.28 [13.62, 20.98] | +22.01 [18.93, 25.09] |
| Conventional RL | +1.49 [−0.09, 3.26] | +0.44 [−0.34, 1.33] |
| Entropy rollout | −5.08 [−6.24, −3.86] | −4.16 [−4.67, −3.61] |

Paired-selector rollout improved on entropy rollout by 0.29 [0.20, 0.38] and 1.02 [0.83, 1.22] points. Its differences from conventional-selector rollout were 0.02 [−0.07, 0.12] and 0.02 [−0.23, 0.29]. The corresponding hybrid gains over four classical continuations were 0.16 and 0.45 points. Rollout uses more computation than direct inference.

**A difficult first action was rare.** Only one of 320 paired system-budget cases required different optimal openings, `add8u_5HQ-parity-023` at budget three. The left optimal first tests were 2 and 6, the right ones 3 and 4. A shared opening with optimal continuations can certify 16/32 rows across both arms. Separate optima certify 17/32. The direct paired selector achieved 14/32 on every seed. The classical portfolio reached 17/32. Matched acquisition skill is poorly tested by the average over these systems.

## Which diagnoses were possible?

The paired selector spent 3.21 tests on single-pin menus and 3.34 on parity menus. Singletons accounted for 32.86% and 46.59% of all episodes. Proved ties accounted for another 25.06% and 16.60%. When the healthy function was true, only 21.91% and 28.36% yielded a complete certificate. **No affordable strategy could certify health alone on any scored menu.** Every pin menu and 316 of 320 parity menus left the healthy row tied even after all seven tests. The four exceptions each needed at least five purchases, verified by [exhaustive subsets](evidence/witnesses.jsonl.gz).

Next replace the answering hardware with the *other healthy implementation* of the same arithmetic operation. A false fault attribution is a completed certificate excluding the declared healthy row. A tie among faults counts. An unresolved verdict does not.

| Declared design | Nominal success, pins | Nominal success, parity | False fault, pins | False fault, parity |
|---|---:|---:|---:|---:|
| Priority encoder | 61.87% | 58.46% | — | — |
| Exact adder | 53.31% | 64.06% | 87.04% | 87.63% |
| Approximate adder | 56.21% | 64.23% | 67.90% | 75.46% |
| Exact multiplier | 59.08% | 62.87% | 51.17% | 83.27% |
| Approximate multiplier | 59.13% | 66.30% | 28.45% | 91.47% |

Across arithmetic designs the paired selector falsely attributed a fault on 58.64% of pin cases and 84.46% of parity cases. It named a single declared fault row on 41.99% and 78.11%. The exact original adaptive policy also falsely attributed faults, on 61.33% and 81.64%.

There are two distinct barriers. First, the rival shared a complete word with at least one nominal function on 154/256 pin menus and 36/256 parity menus. No ordinary sequence could refute the library there. Second, **every policy restricted to currently splitting tests leaves a nominal survivor after either answer**. Such policies cannot force an empty candidate set, even when some affordable measurements would expose the omission.

For an agreed rival the answers on its path are deterministic, so any adaptive refutation yields a fixed witnessing subset of no greater size. [Exhaustive enumeration](evidence/risk.csv) found a refutation within three purchases on 98 pin and 218 parity menus. At four purchases those counts became 102 and 220. Among these four-purchase refutable cases, the learned false fault rates were 86.03% and 92.31%. The example in the [quick start](README.md) exhibits a two-purchase contradiction.

## Keeping the same truths but enlarging the proof requirement

Now the original hardware and all 16 scored truths are correct. Include every full response class of the same design as a possible explanation. This [sensitivity calculation](EXPANSION.md) retains every original action. A completed certificate can become unresolved, or need extra rows even when the conclusion is still resolvable.

| Paired selector outcomes | Single pin | Matched parity |
|---|---:|---:|
| Original certificate | 57.92% | 63.19% |
| Resolvable with expanded interpreter | 23.25% | 13.41% |
| Old positive report remains complete | 9.64% | 8.67% |
| Unique in expanded support | 7.98% | 7.88% |
| Following the old optimum with expanded interpreter | 24.78% | 14.18% |
| Replanning optimally with expanded support | 41.21% | 28.91% |

These [percentages](evidence/expansion.csv) use all nominal trials as denominator. The revised oracle still scores the original 16 truths but must rule out all additional explanations. On the two multipliers, only 1.32% and 0.76% of parity trials remained resolvable for the paired selector. The sampled hard-budget benchmark considerably overstates the achievable diagnostic resolution for the full fault sets.

A [separate histogram-based scorer](validate_transfer.py) regraded all 3,420,160 paths without importing the environment or experiment code. It agreed on all 1,920 checked aggregates. With the expanded reader the paired selector's seed-only 95% intervals are 22.79–23.72% for pins and 13.26–13.56% for parity.

## Checking one designated rival

A single-pin reading constant on all sampled nominal cases, paired with a same-bit null control, was available on 382/384 arithmetic systems. The missing cases were `add8u_0FP-parity-027` and `add8u_5HQ-pins-015`. On the qualifying cases the [exact fixed-target comparison](evidence/frontier.csv) gave the detector a mean optimum gain of 3.47 points on pin menus and 1.00 point on parity menus over the constant control under uniform weights across all 17 rows.

The [guard](GUARD.md) uses the detector only on a history compatible with the rival, at the last purchase or an early stop. With the rival present it always identifies it. The following numbers instead measure **nominal coverage subject to detecting this rival**, averaging within each retained design first.

| Strategy | Single pin | Matched parity |
|---|---:|---:|
| Detector first, then exact planning | 37.46% | 34.12% |
| Guarded paired selector | 46.12% | 54.85% |
| Guarded entropy rollout | 50.87% | 59.60% |
| Guarded classical portfolio | 51.23% | 60.52% |
| Exact adaptive optimum with required detection | 55.49% | 65.96% |

The guarded paired selector exceeded the best detector-first strategy by 8.66 [7.65, 9.70] and 20.74 [20.27, 21.22] points. Guarded entropy rollout retained a 4.74-point advantage in each regime. The paired selector bought the detector on 34.57% and 21.20% of nominal trials. It paid for protecting the rival with a 10.74 and 9.46 point loss relative to the original 16-row task on the same subset. [Detailed estimates](evidence/guard.csv) and [contrasts](evidence/guard_contrasts.csv) include the reader-only strategy. The [exchange proof](DEFER.md) specifies when an optimal detector purchase may be left to the end.

## Identical observations during evaluation, different mistakes in deployment

The [detector substitution](SHIFT.md) keeps the policy, seven ordinary tests, bit budget and 17-row proof model fixed. The detector stimulus also [changes on 379 of 509 menus](../../results/audit/cross-study.json). Replace the final single-pin test with a one-bit function of two pins, calibrated to give the **same raw bit on every one of the 17 rows**. Neither nominal scoring nor the rival trial can reveal which detector was installed.

Now inject an unsampled fault of the nominal design. All 382 single-pin detectors admitted at least one such false match. The two-pin comparator admitted none of the 964 named stuck cases across the four arithmetic designs, with [the conditions and exception for affine readouts](READOUT.md) stated separately. Earlier tests can prevent a detector false match from reaching the final decision. To measure this, we replayed guarded policies on all omitted full response functions, 34,078,354 additional policy-function paths. An independent check counted which functions agreed with the rival on the acquired prefix.

| Guarded paired selector on omitted functions | Single pin menus | Parity menus |
|---|---:|---:|
| Would trigger original detector if always queried | 4.11% | 4.02% |
| Reaches detector in actual policy | 42.33% | 21.28% |
| Falsely identifies healthy rival with original detector | 1.59% [1.55, 1.62] | 0.99% [0.94, 1.03] |
| At least one such counterexample for that menu, budget and seed | 47.14% | 26.79% |
| Falsely identifies healthy rival with comparator | 0% | 0% |

The [rates](evidence/shift.csv) weight each omitted function equally **within each menu**, then use the same retained-case, budget and design weights as the guard. Each menu has between 13 and 398 omitted functions. These percentages are descriptive. They do not imply the corresponding frequencies of faults in physical devices.

For example, on `add8u_0FP-pins-002` the actual unsampled fault is `n_18` stuck high. The seed-101 policy's first two readings agree with the alternate healthy adder. At $(0,0)$ the faulty exact adder returns the integer 2. The alternate implementation returns 3. Reading bit 1 alone identifies the alternate design incorrectly. AND of the low two pins instead leaves the case unresolved. [Raw source-backed examples](evidence/counterexamples.json) give one such failure per arithmetic module.

A [full-word check](COVERAGE.md) found 67 of 509 menus where *even all eight measurements* under the original detector leave the rival identical to an omitted nominal fault. In the exact-adder example above, this holds for three such faults. Requiring the best nominal score and perfect detection forces at least one false rival declaration in 182 of 1,018 menu-budget cases with the original detector. The [exact frontier](evidence/coverage.jsonl.gz) and substitution proof show that the comparator permits the same optimal nominal score alongside zero such errors.

The two-pin detector uses more hardware at unchanged **bit** cost. Its guarantee concerns only this particular rival under the named single-signal fault model. Other positive nominal claims may still be unsound when the true row is absent. Neither instrument controls novel implementation errors beyond the stated support.
