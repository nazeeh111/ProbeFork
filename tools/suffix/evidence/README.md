# Reading and regenerating the evidence

Run from the repository root. [Replay](../replay.py) checks a supplied directory with `--folder`. It reads the original frozen [results](../../../results/) and uses no network service. The [release ledger](../../../results/audit/provenance/ledger.json) binds the underlying model weights and trajectories.

## Finite search

- [limits.csv](limits.csv) gives one row per class of states, original population, original width, number of unused positions and prefix constraint. Policy columns count checkpoints with strictly positive worst margin. `decisive` counts retained records with unequal gains. `min_abs_boundary` takes the smallest absolute value of a policy's **worst** margin.
- [extrema.csv.gz](extrema.csv.gz) stores every individual minimum, plus the smallest failing survivor count and corresponding witness. `repeat_le6` and `triples` overlap. The former includes all menus with at least one repeated word and at most six survivors. The latter allows three clean classes and up to sixteen survivors.
- [scores.csv](scores.csv) contains SHA-256 digests of raw little-endian float32 arrays in C order. Each `width*.npz` holds the sixteen-row feature bank, scores and labels. Rows of `bank` are 34-dimensional inputs sorted by packed bytes. Rows of `logits` index models and columns index features in that bank.
- [reduction.json](reduction.json) records the independent enumeration. [control.json](control.json) contains the nonzero minor, coordinate swaps and numerical control margins. The unsuffixed field names identify the three-coordinate rule. `bounded` and `universal` use two coordinates.
- [replay.json](replay.json) records the full audit. [native.json](native.json) records a second check using the study's native implementation. In each native check, the two counts per policy are ordinary direct execution and execution after the prescribed prefix. `vectors` includes all legal state-action pairs, counting repeated inputs.

## Constructed examples

- [apparatus.json](apparatus.json) records physical outcomes and counts. Its two keys identify the four public single-panel files ending in `-circuit.json` or `-optics.json`. [handoff.csv](handoff.csv) records the policy's action, gain and, where defined, logit margin for each of the first two answers, followed by total scores. `forced_upper` allows favorable ties. `optimistic` also allows arbitrary earlier splitting actions. [padding.csv](padding.csv) varies only the original width in the feature calculation. [handoff-summary.json](handoff-summary.json) condenses both.
- [twins.json](twins.json) lists the original columns followed by the two upgrades and the control. Each `twins-*.json` file contains two physical families under the keys `aperture` and `circuit`. [twins.csv](twins.csv) distinguishes the margin and choice after all-zero prefix answers from the unforced direct count. The lower and upper direct counts allow an independent score perturbation of 0.001 per action. [decisions.csv](decisions.csv) gives the actual paths of the selected unforced witnesses. Successive digit pairs in `history` denote a test index and its answer. `loss` compares optimal continuation with and without forcing the chosen next test.
- [null-proof.json](null-proof.json) and [null.json](null.json) record the [sharp size result](../null.md) and the trained examples. The four files beginning with `null-b` each contain an optical and a circuit realization. [null.csv](null.csv) stores direct counts and bounds allowing independent 0.001 changes to scores.
- The files `null.npz`, `handoff.npz` and `twins.npz` use the same layout as the width banks. They include every reachable state in the stated planning horizons.

## Archived behavior

[traces.csv](traces.csv) gives per-arm results. [trace_totals.csv](trace_totals.csv) pools arms and optimization seeds. `early` counts solved rows not requiring the final purchase. The `distinct` and `repeated` fields classify each realized state by whether any surviving complete words coincide. `states` counts final decisions, `unequal` those with unequal gains, `miss` suboptimal choices and `positive_miss` those suboptimal choices that nevertheless earn a positive gain. These are counts of decisions. `lost_rows` and `repaired` count candidate rows.

[frontier.csv.gz](frontier.csv.gz) contains one record per optimization seed and optical test system for the main model, each covering 64 candidate outcomes. `h2` through `h16` count tradeoffs between a unique ID and the indicated number of ambiguous certificates. `keep_ids` and `keep_all` impose rowwise retention of IDs and of all certificates respectively. [frontier.json](frontier.json) stores estimates and crossed intervals in the order IDs, ambiguous certificates, total.

## Regeneration

The following rebuild writes a new directory and verifies it against the original research inputs. Icarus Verilog is optional. To use it, add `--verilog` to the final replay. A native build is needed only for the last, separate integration check.

```sh
set -e
mkdir -p work
out=$(mktemp -d work/suffix.XXXXXX)
python -m tools.suffix.bounds --write "$out"
python -m tools.suffix.control > "$out/control.json"
python -m tools.suffix.crosscheck > "$out/reduction.json"
python -m tools.suffix.examples --write "$out" > "$out/apparatus.json"
python -m tools.suffix.handoff --write "$out" > "$out/handoff-summary.json"
python -m tools.suffix.twins --write "$out"
python -m tools.suffix.null --write "$out" --double
python -m tools.suffix.archives "$out"
python -m tools.suffix.frontier --write "$out" --check-policy
python -m tools.suffix.replay --folder "$out" --weights > "$out/replay.json"
```

To exercise the checked-in cases with the actual CPU kernels and the original masked actor classes, use these commands. They cover the one-coordinate swaps, all 60 handoff policies and both selected checkpoints for each matched pair.

```sh
python -m experiments.native
python -m tools.suffix.native_check
```
