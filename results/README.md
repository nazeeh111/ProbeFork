# Inspect the evidence

[What the claims cover](../docs/claims.md) · [Reproduce the runs](../docs/reproduce.md) · [Run the offline experiments](../demo/README.md) · [Paper](../output/pdf/probefork.pdf)

The [focused paper](../article/README.md) studies a fixed but unknown calibration. The [technical companion](../paper/README.md) also studies known instruments. The rewards differ. A public identification requires one supported name across the surviving worlds. A class certificate can be valid even when that name is unknowable.

## Trace the public identification result

1. Start with the [first study's trial design](../experiments/unknown/PROTOCOL.md). It changes the reader. Inspect [exact ranges over assisted optima](unknown/tables/optima.csv), [learned contrasts](unknown/tables/contrasts.csv), [trained policies](unknown/fit) and [measurements](unknown/deployment). The [independent implementation](../tools/unknownreplay/README.md) checks decisions independently.
2. The next cohort changes one possible calibration of the same sensor. Read the [generation rules](../experiments/placement/DATA.md), [inclusion ledger](placement/ledger) and [measurement records](placement/data). Every accepted pair has incompatible optimal openings. Each deployment receives the public tables of just its own arrangement. The [physical check](../tools/placementcheck/README.md) reconstructs the responses and forced prices.
3. The [training plan](../experiments/placement/PROTOCOL.md) separates [development](placement/development) from 24 seeds per condition. Start with [Plan seed 26001](placement/reports/plan-26001.json) and follow its digests to [the weights](placement/fit/plan-26001.npz), [draws](placement/draws/26001.npz) and [optimizer records](placement/training/plan-26001.npz). A [second trainer](../tools/placementfit/README.md) rebuilt all 288 fits.
4. [Aperture deployment](placement/deployment/aperture.npz) contains all 320 instruments, both arrangements and 32 worlds per arrangement. Its `roster` indexes policies. Columns encode predictions. `forced` gives optimal counts after each prescribed first test. `specimen` and `spent` store per-trial public success and charges. Compare [seed rows](placement/tables/per_seed.csv), [full summary](placement/tables/summary.csv), [crossed contrasts](placement/tables/contrasts.csv), [sign checks](placement/tables/certificates.csv) and [independent trajectory replay](../tools/placementreplay/README.md).
5. [Portable deployment](placement/portable.json) compares the packaged weights with the original policy. [Recorded-data transfer](../experiments/archival/README.md) and [copy and depth controls](../experiments/refinement/README.md) re-use fitted heads. These are separate analyses. They share source inputs and do not represent new training seeds.

## Could a synthetic input have worked?

The [fresh source comparison](../experiments/structure/README.md) separates the supplied search algorithm from some properties of the training circuits. Inspect the [four input arrays](structure/data/inputs.npz), [fit inventory](structure/fitted.json), [policy trees](structure/deployment), [gains and losses](structure/tables/gains.csv), [bootstrap](structure/bootstrap.npz) and [independent receipt](../tools/structurecheck/audit.json). The [reset experiment](../docs/retest.md) instead asks about the arrangement. Its [exact ratios](../tools/resetlp/certificates.json) require no training.

The [follow-up](../experiments/extension/README.md) applies a rule about names seen once without refitting. The [new population](extension/data/aperture.jsonl.gz), [3,973,120 paths](extension/deployment.npz), [score checks](extension/tables/invariance.csv), [individual changes](extension/tables/gains.csv) and [paired intervals](extension/tables/contrasts.csv) cover all 194 policies. The [source training check](../tools/structurefit/receipt.json) and [independent decision replay](../tools/extensioncheck/README.md) inspect different stages.

## Follow one result back to a measurement

The remainder starts from the earlier **known-setting** study. Its primary test set contains 320 positive-aperture systems with paired instruments, two budgets and 16 possible masks each. The primary selector sees statistics of the candidate responses and receives a deterministic report.

1. Find the two rows marked as primary in [contrasts.csv](tables/contrasts.csv). Read the [local study plan](../experiments/PROTOCOL.md) for the sampling unit and multiple comparisons.
2. Compare [mean scores](tables/policies.csv) and [seed values](tables/seedwise.csv) with the [training records](weights). Seeds index whole fitted policies. Rows from one candidate library share an experimental system.
3. Select a compressed [dataset](datasets) and the corresponding [trajectory array](paths). The [replay guide](../docs/provenance.md) explains the layout and the hashes that connect inputs, weights and decisions. The [independent audit](../tools/studychecks/README.md) reconstructs selected conclusions starting from the evidence.
4. Check [survivor reports](reports) and [invalid claims](../docs/claims.md#reporting-and-misplaced-confidence) separately from the measurements. A resolved class of several names counts as a certificate. Report individual identifications separately when that distinction matters.

## Which evidence answers which question?

| Question | Records | How to check |
|---|---|---|
| Do the histories used to calibrate confidence matter? | [Source and deployment](temperature/tables/summary.csv), [intervals](temperature/tables/contrasts.csv), [class frequencies](temperature/tables/standardized.csv) | [Design, replays and limitations](../experiments/temperature/README.md) |
| Can the frozen runs be reproduced? | [Refits](refits), [trajectory ledger](audit/provenance/ledger.json) | [Numerical provenance](../docs/provenance.md) |
| Do new implementations and new draws agree? | [Replication](replication) | [Independent learning run](../docs/learning-replication.md) |
| What happens with real text inputs? | [Language policies](text), [model inputs](models) | [Prompt controls and native replay](../docs/text-policy.md) |
| How does the selector use an extra decision? | [Planning](lookahead), [decision-by-decision replay](prefix), [policy handoff](handoff) | [Fitted decisions](../docs/handoff.md) |
| Which certificates change? | [Original histories](paths), [preserved successes](retention) | [Retention](../docs/retention.md) |
| Do paired updates help? | [Contexts](contexts), [partners](partners), [gradient covariance](variance) | [Pairing](../docs/pairing.md) |
| Does a change in population size matter? | [Five tests](strict), [64 fresh seeds](confirmation), [six tests](namedsix) | [Original and replication contrasts](../docs/strict.md) |
| Can the opening anticipate useful follow-ups? | [Fixed diagnoses by reading](binding), [follow-up weighting](pooling) | [Two controlled transfers](../docs/binding.md) |
| Can an agent learn from the response matrix? | [Response-table study](incidence) | [New fits and controls](../docs/incidence.md) |
| Can it handle a large conditional population? | [Threshold mixtures](mixture), [scale transfer](scale) | [Exact reduction](../docs/mixture.md) |
| How valuable is feedback about possible tests? | [Full traces](disclosure/paths), [exact summary](disclosure/summary.json) | [Independent public-history checks](../tools/disclosurecheck/README.md) |
| Does verification change incentives? | [Readers](readers), [joint actors](incentives), [witnesses](witness) | [Evidence and credit](../docs/credit.md) |
| Which physical checks used existing measurements? | [Recordings](recordings) | [Dataset design](../experiments/RECORDINGS.md) |
| What happened under standard RL adapters? | [Verdict PPO](sb3), [pooled PPO](pooled-ppo) | [Gymnasium audit](../tools/gymcheck/README.md) |

Use `python -BS -m tools.evidence` at the repository root to verify release file integrity. That comparison cannot establish correctness of the underlying experiments. The same-project [replication guide](../docs/replication.md) describes each independent implementation and its scope. No third-party laboratory validation is implied.
