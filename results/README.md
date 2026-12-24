# Inspect the evidence

[What the claims cover](../docs/claims.md) · [Reproduce the runs](../docs/reproduce.md) · [Run the offline experiments](../demo/README.md) · [Paper](../output/pdf/probefork.pdf)

The main study trained numerical selectors on simulated circuit faults. The primary test set contains 320 positive-aperture systems with paired instruments, two budgets and 16 possible masks each. The primary selector sees statistics of the candidate responses and receives a deterministic report. Separate studies change the input, reader, reward, model class or observation channel.

## Follow one result back to a measurement

1. Find the two rows marked as primary in [contrasts.csv](tables/contrasts.csv). Read the [local study plan](../experiments/PROTOCOL.md) for the sampling unit and multiple comparisons.
2. Compare [mean scores](tables/policies.csv) and [seed values](tables/seedwise.csv) with the [training records](weights). Seeds index whole fitted policies. Rows from one candidate library share an experimental system.
3. Select a compressed [dataset](datasets) and the corresponding [trajectory array](paths). The [replay guide](../docs/provenance.md) explains the layout and the hashes that connect inputs, weights and decisions. The [independent audit](../tools/studychecks/README.md) reconstructs selected conclusions starting from the evidence.
4. Check [survivor reports](reports) and [invalid claims](../docs/claims.md#reporting-and-misplaced-confidence) separately from the measurements. A resolved class of several names counts as a certificate. Report individual identifications separately when that distinction matters.

## Which evidence answers which question?

| Question | Records | How to check |
|---|---|---|
| Can the frozen runs be reproduced? | [Refits](refits), [trajectory ledger](audit/provenance/ledger.json) | [Numerical provenance](../docs/provenance.md) |
| Do new implementations and new draws agree? | [Replication](replication) | [Independent learning run](../docs/learning-replication.md) |
| What happens with real text inputs? | [Language policies](text), [model inputs](models) | [Prompt controls and native replay](../docs/text-policy.md) |
| How does the selector use an extra decision? | [Planning](lookahead), [decision-by-decision replay](prefix), [policy handoff](handoff) | [Fitted decisions](../docs/handoff.md) |
| Which certificates change? | [Original histories](paths), [preserved successes](retention) | [Retention](../docs/retention.md) |
| Do paired updates help? | [Contexts](contexts), [partners](partners), [gradient covariance](variance) | [Pairing](../docs/pairing.md) |
| Does a change in population size matter? | [Five tests](strict), [64 fresh seeds](confirmation), [six tests](namedsix) | [Original and replication contrasts](../docs/strict.md) |
| Can an agent learn from the response matrix? | [Response-table study](incidence) | [New fits and controls](../docs/incidence.md) |
| Can it handle a large conditional population? | [Threshold mixtures](mixture), [scale transfer](scale) | [Exact reduction](../docs/mixture.md) |
| How valuable is feedback about possible tests? | [Full traces](disclosure/paths), [exact summary](disclosure/summary.json) | [Independent public-history checks](../tools/disclosurecheck/README.md) |
| Does verification change incentives? | [Readers](readers), [joint actors](incentives), [witnesses](witness) | [Evidence and credit](../docs/credit.md) |
| Which physical checks used existing measurements? | [Recordings](recordings) | [Dataset design](../experiments/RECORDINGS.md) |
| What happened under standard RL adapters? | [Verdict PPO](sb3), [pooled PPO](pooled-ppo) | [Gymnasium audit](../tools/gymcheck/README.md) |

Use `python -BS -m tools.evidence` at the repository root to verify release file integrity. That comparison cannot establish correctness of the underlying experiments. The same-project [replication guide](../docs/replication.md) describes each independent implementation and its scope. No third-party laboratory validation is implied.
