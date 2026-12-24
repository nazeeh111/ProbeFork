# Evidence-credit audit findings

On 320 new optical systems, giving the measurement policy the terminal evidence bit raised the rate of conclusive records by **28.75 percentage points** and verified diagnoses by **27.74 points** relative to signed credit. A treatment using just that bit for measurement credit performed similarly. The tested agents used the same public observations at deployment. The extra bit is supervision during training.

This is a second implementation within the same research project. It checks the [study design](../../experiments/incentives/PROTOCOL.md) and [released results](../../results/incentives/). Both the design and this audit follow the earlier joint-actor findings. The protocol was recorded locally. This audit adds no outside-laboratory replication.

## What the two planned effects measure

A conclusive transcript isolates one complete equivalence class under the available tests. A certificate additionally requires an exact set of surviving candidates and a valid identification or ambiguity claim. A valid unresolved response earns zero and counts toward overall validity. An invalid report earns minus one.

| Cohort and outcome | Signed | Priority | Difference in points | Crossed interval in points |
|---|---:|---:|---:|---:|
| Fresh conclusive | 37.91% | 66.67% | +28.75 | [19.88, 36.86] |
| Fresh certified | 34.68% | 62.41% | +27.74 | [16.37, 38.37] |
| Homometric conclusive | 38.53% | 67.23% | +28.70 | [21.11, 35.92] |
| Homometric certified | 35.04% | 62.92% | +27.88 | [17.94, 37.53] |

The first two intervals have nominal coverage 97.5% each, accounting for two planned comparisons. The structural results and other diagnostics use descriptive 95% intervals. Both reader parameterizations, arms, horizons and true rows are averaged within each seed-system observation. Each of 10,000 draws resamples 12 optimization seeds and the full set of systems independently, with paired interventions retained. See the [192 contrast rows](../../results/incentives/tables/contrasts.csv).

Every seed gained evidence on the fresh systems. Eleven of twelve gained verified diagnoses. At seed 239, evidence rose by 27.57 points but certification fell by 4.43 points. The priority count reader can fail even on a singleton. Dropping any one seed and any one fresh system together left an increase between 26.91 and 31.40 points for conclusive records and between 25.57 and 30.72 points for verified diagnoses. These are post hoc sensitivity ranges.

## Limits on the interpretation

* The fresh priority group issued unsupported claims on 1.48% of episodes, compared with 2.51% under signed credit. The difference has a descriptive interval of [−3.42, 2.70] points. Overall report validity changed by −1.02 points [−7.38, 3.27]. The evidence does not establish that priority reduced unjustified certainty.
* Training with the counterpart as a baseline changed fresh certification by −0.029 points [−0.143, 0.076] relative to priority. Priority minus evidence-only changed it by −0.008 points [−0.042, 0.015]. The two intervals include zero. The large improvement over signed credit does not establish a benefit for either refinement. A separate [raw-gradient calculation](BASELINE.md) explains why the effect of using a partner baseline can depend on the horizon.
* With an ideal reader, entropy-greedy achieved 66.58% on the fresh cohort. Priority reached 66.67% conclusive and 62.41% certified. The post-design crossed interval for the difference in conclusive records was [−0.068, 0.257] points. The optimal adaptive tree reached 76.21%. [Classical comparisons](classical.json) use the same resampling convention and carry no multiplicity adjustment.

## Which rows changed?

The [switch tables](receipt.json) compare both interventions on the same context and true row. They include 491,520 paired fresh outcomes. These outcomes are accounting units. The inference above clusters them by seed and system.

* Priority reached conclusive evidence on 161,371 previously inconclusive cases and lost it on 20,036 cases.
* It correctly certified 142,478 newly conclusive cases. It lost 18,151 certificates on cases that became inconclusive.
* On cases where both policies reached conclusive records, it gained a net 12,016 correct certificates. The three contributions sum to a net gain of 136,343.

Both measurement and reporting weights can change across these policies. In the evidence-only control, the two reader parameterizations made identical measurements in all 442,368 paired training histories and 344,064 paired deployment histories. With those same experimental records, the basis reader recovered 20,898 fresh and 8,468 structural certificates relative to the count reader. The count reader failed the universal inequalities at seeds 127 and 239. This is a descriptive comparison within the evidence-only treatment.

## Verification record

| Check | Outcome |
|---|---|
| Prior populations | 22 archives, 9,680 systems and 33,024 table fingerprints reconstructed |
| New cohorts | All 193,536 optical predictions, all twin pairs and 1,792 planning references verified |
| Training | All 120 fits, 46,080 updates, 4,423,680 episode records and 1,560 saved snapshots verified |
| Optimization error | Largest absolute discrepancy in saved coordinates below $6.30\times10^{-12}$ |
| Evaluation | All 3,784,704 reports and 192 contrast rows checked, largest numerical discrepancy below $1.49\times10^{-16}$ |
| Public scoring API | 550,578 report cases, including 547,244 invalid submissions |

The twenty-four signed controls repeat previous fits by design. The ten treatments share 221,184 random pair assignments across twelve seeds. Each seed saw all 1,536 training families. Together they saw 24,575 of 24,576 possible family-row pairs. The gradient norm cap never activated in the independent NumPy replay. A separate netlist study shares 64 numerical seed labels with the new homometric cohort. It used a distinct generator and had no matching table fingerprints.

The [audit receipt](receipt.json) includes every per-fit discrepancy, deployment identity and count. The [integration record](integration.json) covers score handling, physical simulations and a separate regeneration of both cohorts. See [reproduction instructions](README.md).
