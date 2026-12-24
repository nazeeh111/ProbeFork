# Reading and verifying the archives

All paths below are relative to [evidence](evidence/). The [file manifest](sha256.json) covers every archived byte. `python -m tools.netlists hashes` also checks the five RTL files, the external license and the protocol digests. These local checks give corruption detection and replay targets. They provide no external timestamp or signed attestation.

The local pre-scoring snapshot pinned the study plan, credits, original modules and the initial lowering and library code. Other experiment code was written during the study. The released lowering was reformatted. The library now computes its bit mask from the number of candidates, which remains 16 for every scored case. Other edits simplified a design-name condition, added type annotations and clarified the Pareto table wording in the credits. A separate generator run reproduced all eleven sampling and system files byte for byte. These checks support reproducibility within the current workspace. They do not establish independent preregistration.

## Systems and source validation

| Files | Producer | Contents |
|---|---|---|
| `pilot.json` | [pilot](pilot.py) | Feasibility of the bounded matcher in 16 pin and 12 parity draws per design. No scored policies. |
| `sampling.json` | [generate](systems.py) | Protocol and sixteen main exclusion archives by SHA-256. |
| `<design>.json` | [generate](systems.py) | Lowered gates, full response-function aliases and digests, counts of attempts and rejections. |
| `<design>.jsonl.gz` | [generate](systems.py) | One system per line, including the RNG seed, selected function IDs, physical representatives, tests, columns, matching slot, optional peer readings and detector. |
| `*.u32.gz`, `*.rtl.json` | [simulate](icarus.py) | Original-source force results and distinguishing input vectors. |
| `equations.json`, `*.equivalence.log.gz`, `*.mutant.log.gz` | [equations](equations.py) | SAT results and a negative control for each circuit. |
| `readouts.json`, `stimuli.json` | [readout](readout.py) | Complete words for the two-pin examples, paired input census. |
| `*.sweep.gz`, `sweep.json`, `expanded.jsonl.gz` | [sweep](sweep.py) | Every installed input against every named stuck case. Each expanded row lists the seven-bit word for every full-function class. |
| `*.detectors.gz`, `detectors.json`, `alarms.jsonl.gz` | [instruments](instruments.py) | Additional complete single-fault sweeps on detector and control stimuli, and all function IDs triggering a check. |

Indices start at zero. An experiment is `[output_mask, input_vector, invert]`. Read the parity of the selected output bits, XOR with `invert`. Bit $i$ of column $j$ gives declared candidate $i$'s response to test $j$. Bit $j$ of a response word is the answer to test $j$. In the ordinary regime `ordinary` is the only arm. In matched systems the scored arms are `left` and `right`. The six-test `base` and the seven-test `control` support the matching checks.

The Icarus sweeps store little-endian unsigned 32-bit output words. The dynamic testbench order for the first replay is explained in [the equivalence note](EQUIVALENCE.md). The two larger-support force passes use ordered signal names, stuck zero then one per name, then ascending unique inputs. The corresponding compressed streams omit the repeated healthy prefix. Reported stream digests include it.

## Decisions

[Scoring](evaluate.py) applies the original inference and [one-step planning code](../../experiments/lookahead.py). `checkpoints.json` stores the 60 trained model digests. The 12 initializations use the original activation banks. `batching.json` compares all 72 direct policies under a second grouping of reachable states. It counts differing paths, roots, outcomes and whole-menu scores. A second batching procedure exercises the inference pipeline on the same machine.

Each `<design>-<budget>.npz` contains 128 menus and 167 policy/seed entries. Read with `numpy.load(path, allow_pickle=False)`.

| Key | Interpretation |
|---|---|
| `ids`, `columns` | System ID plus arm, and seven response columns. |
| `q`, `cost` | Optimal nominal successes and total purchases after cost tie-breaking. Column 0 is unrestricted. Columns 1–7 force first actions 0–6. |
| `fixed`, `subset` | Best fixed count and one optimal subset bit mask. |
| `names` | Controllers in the order used by all trajectory and intervention arrays. |
| `traces` | Signed test indices indexed by controller, menu, truth, purchase. `-1` represents stopped time steps. |
| `live`, `cell` | Final nominal survivor mask per trajectory, and complete signature-class mask per menu and truth. Equality is certified success. |
| `nodes` | Counts of nonterminal states in the planning graph by depth. |

The numerical selector is `smol`. `smol_init` uses the matching initialization, `smol_standard` the conventional update on the same pool, `smol_ordinary` an ordinary training pool, `smol_summary` reduced features and `grid` a learned lookup table. A colon and integer suffix identify the seed. `step_` means one-step improvement by simulating a fixed continuation. `step_classical` compares continuations from entropy, class balance, EC² and a last-purchase heuristic. `step_hybrid` substitutes `smol` for class balance. See [training and baselines](../../experiments/PROTOCOL.md).

## Optima and sensitivity checks

| Files | Producer | Contents |
|---|---|---|
| `reference.jsonl.gz` | [reference](certify.py) | Independent nominal scores and costs, minimum contradictions, random subset counts, strict optima and exact detector thresholds. |
| `policies.csv`, `seeds.csv`, `contrasts.csv`, `totals.json` | [tables](tables.py) | Every controller's replay, seedwise values, paired intervals and exact counts. |
| `frontier.csv` | [tables](tables.py) | The group `split` means the rival previously shared a complete ordinary response word. `prior-distinct` means it already differed. The denominator for a detector comparison is `sentinel_available`. |
| `late.jsonl.gz`, `detection_batches.jsonl.gz` | [defer](defer.py) | Optimal rival path with any detector purchase last, and optimal fixed batch under mandatory detection. |
| `witnesses.jsonl.gz`, `risk.csv` | [risk](risk.py) | Smallest healthy-class witnesses, rival compatibility and independent attribution rates stratified by refutability. |
| `expanded_optima.jsonl.gz`, `expansion.csv` | [expanded](expanded.py) | Optimal and realized coverage with the larger proof support, still averaging the original 16 truths. |
| `guard.jsonl.gz`, `guard.csv`, `guard_contrasts.csv` | [guard](guard.py) | Per-controller nominal masks before the designated check and purchase counts for the rival. The CSVs report outcomes and contrasts with that intervention. |
| `shift.jsonl.gz`, `shift.csv`, `counterexamples.json` | [shift](shift.py) | For each guarded policy, counts of omitted functions reaching the check or falsely labeled as the rival. Includes source-backed examples where available. |

The [coverage solver](coverage.py) writes `coverage.jsonl.gz`, one exact frontier per menu and budget. `permanent` lists omitted full-function IDs sharing every rival reading with the original detector. `single` and `nonlinear` give nondominated false rival counts, nominal successes and a witnessing action path for each detector.

For a concrete decoder see [the trace inspector](trace.py). Rates are fractions, with blank entries where the comparison is inapplicable. `avg` weights the two budgets equally. See [the study plan](PROTOCOL.md) for the sampling unit. Nominal performance covers five designs. Rival comparisons use just the arithmetic modules. The uncertainty intervals are conditional on the chosen hardware, installed menus and original training pool.


In `policies.csv`, `peer_excluded` means that the **declared healthy row** was excluded when the actual answers came from the alternative implementation. `false_fault` also requires a positive certificate. `false_singleton` and `false_tie` partition that error. The fields `healthy` and `healthy_alone` use the declared healthy implementation as truth. The former accepts a proved tie including it, and the latter requires a singleton.

The [portable audit](portable.py) calls `Bench.draw` on each accepted seed with one permitted attempt, then expands the shipped selector's decision tree and checks the rival path of the recorded policy via the scalar `LastCheck` controller. The [standalone validator](validate_transfer.py) rebuilds survivor sets directly from the purchased subsets and counts wider-support matches with independent histograms. It reports conditional seed intervals for the paired selector.
