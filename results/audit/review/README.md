# Internal review records

These JSON files are **historical diagnostics from the internal review**. They include partial analyses, inventories made while campaigns were running and intentional failures. For current scientific estimates, use the [study tables](../../tables/), the [verified evaluation ledger](../provenance/ledger.json) and the [claims and evidence map](../../../docs/claims.md). The [rescore tools](../../../tools/rescore/README.md) reproduce selected records directly from the release data.

- [Primary recalculation](main_complete.json), [ablation analysis](ablation.json), [design](design.json) and [root bounds](bounds.json) concern the numerical experiment.
- [Diagnostics](diagnostics.json) document why accepting partial panels or a reduced roster as a primary analysis was unsafe. In particular the rows marked primary with four seeds describe an interrupted evaluation. The current analyzer requires all 12 seeds and distinguishes diagnostic subsets. Regression tests in [test_provenance.py](../../../tests/test_provenance.py) cover these cases.
- [One-state sensitivity](singleton_sensitivity.json) and [the tie diagnostic](batch_drift.json) examine arithmetic effects of changing how states are batched. The latter explicitly normalizes identical features to their first occurrence. It is a separate computation.
- [Optical readers](reporting_optics.json), [wide readers](reporting_wide.json), [calibration checks](validation.json) and [the width-14 case](width14.json) are separate from checks of measurement choices.
- [Checkpoint recalculation](checkpoints.json) addresses the separately implemented training experiment. For scope and limitations see the [replication report](../../../docs/learning-replication.md).

Inventory and timing snapshots are not release manifests. A file listed in one of those records may have gained later checks. These records were made in the same development project and have no external audit or timestamp authority.
