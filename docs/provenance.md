# Replaying the numerical selector study

The [checkpoint replay ledger](../results/audit/provenance/ledger.json) covers all **76 archives and 29,203,456 trajectories** in the [numerical study](../experiments/PROTOCOL.md). Regenerating the actions and terminal candidate sets reproduced every saved array. The aggregate counts were 97,174,717 measurements and 18,215,312 certificates. These totals include all policies and repeated views of the same systems. The primary analysis uses 320 optical systems crossed with 12 training seeds.

The replay used the saved weights, the project's feature kernel and the original batched decision algorithm. It checked inference from the final checkpoints.

A [separate run from initialization](../results/refits/main.json) repeated all 120 optimizations, a total of 4,423,680 training episodes. The [comparison](../tools/compare_replay.py) found the same learned tensors, numerical training histories, 76 evaluation archives by typed content, and seven score tables after excluding timing fields. Companion runs checked the [24 reader fits](../results/refits/readers.json) and [96 text policies](../results/refits/text.json). These are same-code reproductions on the recorded CPU stack. The [six-seed internal replication](learning-replication.md) changes implementation, training pool and evaluation systems. Neither check implies bitwise agreement on other hardware.

## Verify the release and reproduce the tables

Run from the repository root with Python 3.11 or later and NumPy 2. The fast check verifies the source and input hashes, the complete file inventory, every archive's byte hash, typed arrays and totals. Table generation checks the relevant arrays against the ledger before reporting results. Neither command requires PyTorch or a compiled kernel.

```sh
python -m experiments.provenance
python -m experiments.stats results/paths work/selection-tables
```

The released [contrasts](../results/tables/contrasts.csv) contain two primary rows. Both average the left and right arms and budgets three and four within each system. The paired model gained 26.70 percentage points over initialization (97.5% crossed interval +22.10 to +31.30) and 0.76 points over conventional RL (−0.37 to +2.14). The six CSV files from the table command matched the released files byte for byte on the replay machine. Floating-point output can vary across numerical libraries.

```sh
python - <<'PY'
from pathlib import Path
for name in ("seedwise", "policies", "pairs", "contrasts", "impact", "upgrade"):
    file = name + ".csv"
    if (Path("work/selection-tables") / file).read_bytes() != (Path("results/tables") / file).read_bytes():
        raise SystemExit(f"Difference in {file}")
    print(file, "identical")
PY
```

## Regenerate decisions from checkpoints

Full replay needs the project's `train` dependencies and a C++17 compiler. Omit the build command if the current native kernel is already built.

```sh
python -m experiments.native
python -m experiments.provenance --replay --progress work/selection-replay
```

Start with a fresh progress directory. After interruption, rerun the same command to check and reuse completed panels. Each receipt binds the full source, input and runtime inventory to one file and its array hashes. A changed receipt or archive fails verification. Only reuse receipts you created and trust. Omit `--progress` for an independent run from scratch. Neither mode writes into the released paths or checkpoints.

The [verifier](../experiments/provenance.py) reads the [frozen configuration](../experiments/run.json) and [cohort plan](../experiments/test.json). It checks checkpoint metadata against the logs, training tables and treatment assignments. For every cohort, budget and arm it generates the panel from its catalog, then opens the saved trajectories for comparison. It also checks the prediction matrices, scores and costs against the separate [oracle records](../results/oracles).

| Source | What the replay checks |
| --- | --- |
| 120 final checkpoints | Ten training conditions in order for each of the twelve seeds |
| 24 initializations | The direct actor and the numerical actor rebuilt from its seed and corresponding frozen activation bank |
| 14 references | Six classical policies and eight random informative policies, with RNG seeds 80941 through 80948 per panel |
| 76 panels | Both budgets on nine four-arm cohorts and two single-arm cohorts |
| 158 policies per panel | Every selected probe, stop, terminal mask and complete indistinguishability class for every truth |

The ledger records SHA-256 hashes of 275 input files and ten evaluation sources. Its reference block and each seed block cover the ordered policy names, traces and terminal masks. The metadata digest covers system IDs, columns, slots, signature classes and oracle quantities. Every block includes array types and dimensions. This lets a merge verify an ordered subset even when its ZIP container differs. The ledger is a local replay record. To check its claims independently, run the full replay from trusted source and inputs.

The [original source bundle](../results/audit/frozen-source.tar.gz) retains the files listed in the [pre-run manifest](../results/audit/freeze.json). The current evaluator adds checkpoint identity checks and regenerates cached panels before accepting them. The [regression tests](../tests/test_provenance.py) compare the decision, scoring and evidence-replay functions with the frozen source. No archived action or numerical result was rewritten.

## Diagnose a smaller run

A primary report requires the configured systems in order, the full ordered roster, both budgets and all arms of the selected optical cohort. Its training and evaluation catalogs must match the [released population hashes](../results/audit/datasets.json). The analyzer rejects duplicate, missing or reordered identities. It also rejects legally consistent traces exchanged between two policies.

For a small replay, the following commands use the first four configured seeds and one ordinary cohort. The model list follows the order in `run.json`.

```sh
python -m experiments.evaluate results/weights work/selection-part \
  results/datasets/raw-circuit.jsonl.gz --seeds 101 113 127 139 --horizons 3 4 \
  --modes smol smol_standard smol_shuffled smol_ordinary smol_summary \
  smol_frozen random_bank grid paired standard
python -m experiments.stats work/selection-part work/selection-diagnostic \
  --cohorts raw-circuit --diagnostic
```

The diagnostic option accepts a nonempty ordered subset of configured seeds with every condition present. Every CSV row carries `diagnostic=1`. All contrasts carry `primary=0` with descriptive 95% intervals. A new set of weights can be checked directly by adding `--checkpoints PATH` to that diagnostic command. This rescoring path needs PyTorch and the native kernel.

For a new full study, keep the new `datasets`, `oracles`, `weights` (including logs) and `paths` under one separate results root. If joining batches, pass `--checkpoints PATH` to `experiments.merge` to verify them against the new weights. Without that option the merger checks the released ledger by default. Supply the batch directories in seed order. Once all archives are present, generate and verify a separate ledger. If the training or test populations changed, add `--diagnostic` to the final command.

```sh
python -m experiments.provenance --results work/new-study --replay \
  --write work/new-study/audit/provenance/ledger.json
python -m experiments.provenance --results work/new-study
python -m experiments.stats work/new-study/paths work/new-tables --results work/new-study
```

## Batch layout and ties

The [frozen selector](../experiments/evaluate.py) starts with one node per system in catalog order, separately for each arm and budget. At each depth it drops states with no informative probe, keeping the order of the remaining states. It scores contiguous chunks of up to 1,024 states in float32. A single decision applies to all surviving truths at each node. The next frontier concatenates the positive children of all active nodes, then all negative children in the same parent order.

PyTorch's `argmax` chooses the first index among equal **computed logits**. Equal input features can yield slightly different float32 scores under a different matrix layout. On the left menu of `optics-00007`, seed 101, budget three, probes 2 and 6 had identical features at live mask 45083. With one state per forward call their scores were approximately 19.29668236 and 19.29668427. For truth 0, the archived batch chose zero-based probes `[1, 5, 2]` and stayed unresolved. The single-state call produced `[1, 5, 6]` and identified that truth.

The [single-state comparison](../results/audit/review/singleton_sensitivity.json) covers only the paired and restricted numerical models at seed 101 on all 320 left optical menus at both budgets. Of 20,480 paths, 333 changed. All 68 first disagreements involved equal features. Certification changed for 46 truths, with 23 gains and 23 losses. Every system retained its certified count in this comparison. A [separate diagnostic](../results/audit/review/batch_drift.json) mapped the winning probe to the first legal probe with identical features and recovered all 20,480 archived paths. This rule was never used in the frozen study. These observations give no guarantee of exact per-truth agreement across other layouts, CPUs or policies.

The full replay used one CPU thread on arm64 macOS with Python 3.12.13, NumPy 2.5.5 and PyTorch 2.15.0. Keep the archive and investigate any mismatch before reporting an alternate execution as an exact reproduction.
