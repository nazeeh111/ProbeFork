# Independent calculation of panel optima

[The reference program](../tools/replicate.py) reconstructs every response from an apparatus, computes the achievable number of certificates and replays an optimal policy against every candidate. It uses Python 3.11 or newer and only the standard library. It was written from the experiment specification, domain descriptions and serialized panels without inspecting or importing the benchmark planner, simulators or training code.

This is a second implementation within the same project. It shares the measurement model, examples and candidate lists. It checks finite noiseless design calculations. External replication, physical measurements, generator prevalence, learned policy performance and independence of training and evaluation sets need separate evidence.

## Run the public examples

Run these commands from the repository root.

```sh
python3 -I -B -S tests/test_replica.py -v
python3 -I -B -S tools/replicate.py --examples \
  --results-sha256 bda2d97390a02b43c94e4ee0ebe37be42a65d1aa43568436b4c0727ecbf64f1d
```

The [optics examples](optics.md) use four queries. Each table entry counts candidate rows. Left and right mean positive and negative reference phase. A shared first action may have a different optimal continuation in each arm.

| Pair | Rows | Base adaptive | Left adaptive | Right adaptive | Left fixed | Right fixed | Best first probes, left / right | Best shared sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Fork | 16 | 16 | 16 | 16 | 12 | 11 | 1 / 6 | 30 of 32 |
| Crossing | 17 | 14 | 11 | 15 | 6 | 6 | 8 / 1 or 10 | 25 of 34 |

For Fork, all 16 rows have an individual certificate in each arm. Only 12 and 11 respectively can be solved by a single fixed subset. For Crossing the two arms have 13 and 17 individually reachable rows. Their adaptive optima are lower. The policy must choose a measurement before it knows which row it faces.

The [tests](../tests/test_replica.py) also embed the original apparatus, candidate lists, polarities, budget and archived column values for three development records. They can run without the development archive. The listed observations cover 1,296 response bits including shared columns in each arm. The budget is three queries per candidate. Each panel has 16 candidate rows.

| ID | Base | Left | Right | Control | Fixed left / right | Adaptive cost left / right |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| pilot-00000 | 10 | 6 | 6 | 10 | 5 / 5 | 48 / 48 |
| pilot-00008 | 9 | 8 | 8 | 9 | 5 / 5 | 48 / 48 |
| pilot-00028 | 8 | 7 | 8 | 8 | 6 / 6 | 42 / 48 |

## Check a catalog

Pass one or more JSON Lines files, optionally gzip compressed. Records contain an `id`, a `budget`, packed `columns` by arm and either a `family` or a single `panel` under the `random` arm. The low bit of each archived column belongs to row zero. The program checks all bits before planning. Each successful file produces a summary on standard error. Standard output contains one JSON object per record, ordered as in the input. Require a zero exit status before using any streamed results.

```sh
python3 -I -B -S tools/replicate.py path/to/catalog.jsonl.gz > replica.jsonl
```

Use `--id` repeatedly to select specific records. Use `--summary-only` to suppress individual results while still solving every selected record and hashing the same output. Optional pins apply once per input, in argument order. The input digest covers the original file bytes including gzip headers. The record count includes unselected IDs. The output digest covers the selected compact JSON lines with sorted keys and a final newline after each record.

The following check uses the original local development archive when available.

```sh
python3 -I -B -S tools/replicate.py work/dev/pilot.jsonl.gz --summary-only \
  --count 128 \
  --sha256 ff47712dfad15c3d52a68cc8ce1199323db2bbabca44585c10da1f42b0d8f7db \
  --results-sha256 421171ba5ae9bd6fbd975e95c7f87ed50fada7484e3289409c59300a832623c5
```

The run verified 55,296 bits across 128 circuit families. Each arm totals 2,048 equally weighted candidate rows. All 128 pairs passed the matching checks. **None had disjoint sets of optimal first actions.** The two illustrative optical examples were selected for this property. The pilot provides no estimate for a cohort conditioned on disjoint optima.

| Arm | Reachable | Adaptive | Fixed | Adaptive cost | Added first | Added forbidden |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1,815 | 999 | 757 | 5,906 | — | — |
| Left | 1,812 | 855 | 653 | 5,824 | 741 | 813 |
| Right | 1,809 | 857 | 656 | 5,836 | 739 | 813 |
| Control | 1,879 | 1,034 | 785 | 5,987 | 891 | 999 |

## What is checked

**Measurements.** The [circuit](circuit.md) evaluator packs the stimuli into separate bit positions, propagates the entire batch through the gates for each candidate and reads each requested wire. The optical evaluator groups signed aperture weights by phase modulo four and cancels opposite phases before adding the complex reference. Integer threshold comparisons are exact. The stored polarity is applied to every probe. The added probe can have a different polarity in each arm.

**Matching.** The two expanded menus must induce the same partition of candidate indices and refine at least one original class. Removing the added column must recover the original rows. The control, when present, must preserve the original partition and have the same marginal frequency of positive readings as the added measurement. In each expanded arm the program counts positive readings and joint positives for every pair of probes. For binary values these counts and the sample size determine the full one- and two-probe distributions. It repeats the comparison with one vote per row, one vote per distinct signature and one vote per signature separately for each class size. The `matched` object gives the number of votes in each check.

Checking each class size matters. The tests construct discrepancies of +1, −2 and +1 among classes of sizes one, two and three. Both the unweighted sum and the size-weighted sum vanish. The per-size check catches the mismatch.

**Adaptive optimum.** A state is the set of full response classes consistent with the data. Each class has weight equal to its number of rows. A single remaining class certifies every row in it. Stopping in an unresolved state earns zero. A test partitions a state into two children. Add their optimal counts, add their costs and charge one query for every row in the state. Maximize count first and minimize total cost among ties. This permits stopping when a branch can no longer certify any row. A test constant on the state cannot help. A used test is constant on every descendant, so no separate action history is needed for this recurrence.

**Fixed optimum.** The program partitions rows for every subset up to the budget. A class scores when it is alone in its cell. This gives the exact best fixed count and each row's shortest individual certificate within budget. A path certifying one row can always be replayed as a fixed subset for that row. The union of such successes gives an upper bound for every policy.

For the fixed cost, keep the shared order of probes but allow early stopping. After a prefix, a cell still pays for the next test exactly when it contains multiple classes and at least one class can be solved by the final subset. The charged mass depends only on the prefix set and the final solved classes. The program minimizes this sum over orders of all count-optimal subsets. The tests cross-check both optimizers against exhaustive small trees and ordered designs on uncompressed candidate lists.

## Reading a result

- `rows` contains the reconstructed signatures, indexed from zero. `classes` counts distinct signatures. `min_depth` gives individual certificate lengths, with null for an unreachable row. `reachable` counts rows with a finite length within budget.
- `count` is the optimal adaptive success count. `cost` is the sum of queries over all rows, including failures. Divide each by `n` for success probability and expected queries. `paths` gives the chosen probe sequence per row. `certified` lists successful row indices.
- `root_scores` and `root_costs` force each first probe, charging for it even on hopeless branches. `best_roots` includes all first actions attaining the optimal count. `chosen_root` breaks ties by cost then index and is null for immediate stopping.
- `fixed_count` is the exact fixed optimum. `fixed_order` orders the probes in `fixed_subset` to minimize total cost among the optimal fixed designs with early stopping. `fixed_cost` charges those measurements. The separate `shortest_subset` gives a shortest count-optimal subset. Executing that subset in full costs its length times `n`.
- `first` forces the added probe first. `never` forbids it throughout while retaining the full menu's resolution requirement. The control without its extra test must reproduce the base optimum. The left and right arms must have identical forbidden optima.
- `shared_best_sum` is the largest sum of left and right root scores at a common index. `gap` subtracts this from the sum of their separate optima. Divide by twice `n` for the least possible mean regret under a common first-action distribution and equiprobable arms. A policy using the complete apparatus can choose different distributions.

The calculation is exhaustive. The number of fixed subsets grows as the sum of binomial coefficients through the budget. The program streams records individually and is intended for small finite menus.
