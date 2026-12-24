# Independent recalculations

These are portable versions of checks made during the internal research audit. They read the same observations as the project analyses. They recompute selected quantities and compare them to the [audit records](../../results/audit/review/README.md). See the [complete selection replay](../../docs/provenance.md) for the separate exercise of reproducing every numerical evaluation path from the fitted models.

Start in the repository root with Python 3.11 or later, NumPy 2 and normal Python assertions enabled. All of the commands below read the archived evidence in place. The first group uses plain array operations.

```sh
python -m tools.rescore.primary
python -m tools.rescore.reader_scores
python -m tools.rescore.validation
```

| Module | Check |
|---|---|
| `primary` | Reconstruct the surviving set from observed readings, check equal histories make equal moves, and recompute the optical contrasts, bootstrap intervals and root statistics |
| `reader_scores` | Rebuild the predictions of both kinds of trained readers on optics and wide circuits and check calibration and types of failure |
| `validation` | Rebuild the temperature-selection results for each seed from the saved validation evidence |

The next group needs the [native measurement summaries](../../experiments/kernels.cpp). It shares this feature implementation with the trainer. No additional compilation is needed if the kernel is up to date.

```sh
python -m experiments.native
python -m tools.rescore.design
python -m tools.rescore.bounds
python -m tools.rescore.ablation
python -m tools.rescore.checkpoints
```

| Module | Check |
|---|---|
| `design` | Reconstruct the split identifiers and invariants and test matching, including the restricted initial features |
| `bounds` | Bound root choice when a common scalar scorer sees repeated features and receives optimal continuation |
| `ablation` | Recalculate descriptive control effects and the influence of individual seeds |
| `checkpoints` | Independently evaluate the six-seed replication policies with a NumPy implementation of the scalar encoder and scorer, on the supplied native features |

The final script uses the original PyTorch scorer and native inputs to probe numerical sensitivity at seed 101. It deliberately changes the layout of the batch. It should recover the archived **sensitivity result**, which includes paths that change when evaluated separately.

```sh
python -m tools.rescore.batch_drift
```

All eight commands ran against the release evidence. Output comparisons allow relative error $10^{-10}$ or absolute error $10^{-11}$ for two floating-point values. Arrays, categories and counts are compared at corresponding keys and positions. The last exercise is sensitive to PyTorch version and processor. Use the [execution notes](../../docs/reproduce.md) to interpret a difference on another machine.
