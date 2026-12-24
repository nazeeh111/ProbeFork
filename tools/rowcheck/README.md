# Which diagnoses fit in the same tree?

In a pair of 22-row, six-test instruments, every fixed subset certifies the **same named rows** on both sides. The two instruments also agree on every fixed histogram of cell sizes and every labeled distribution through two tests. With three adaptive purchases one instrument can certify four cases and the other three.

With five shared test columns, one replacement, distinct binary rows and these same matching requirements, three different questions have different population thresholds. Each minimum below is for three purchases. See the [proofs and exhaustive searches](bounds.md#finite-results).

| Question | Minimum rows |
|---|---:|
| Can forcing a particular first measurement change the attainable count between arms? | 18 |
| Can the optimal count itself differ? | 22 |
| Can the arms have disjoint sets of optimal first measurements? | 26 |

The [paper](../../paper/rows.tex) gives the general construction. A separate [replay of the archived policies](#what-happened-on-the-optical-hold-out) asks a retrospective question using released inputs. It performs no retraining.

An even stronger match keeps the entire response law and every adaptive score fixed. A [within-class exchange](swaps.md) can still change the price of including one named case. Nine rows, five tests and three purchases are necessary and sufficient. These pure exchanges are deliberately excluded from the benchmark's strict intervention families.

## Inspect the first example

Test indices and row numbers start at zero. Bit $i$ of each integer in [verify.py](verify.py) gives the answer on row $i$. For `same-rows` the old columns are `3095754, 3395340, 3944448, 4178160, 4194048`. Append `3844774` for A or `3839321` for B. A separate control `65520` preserves the old partition.

- The sole best fixed subset is $\{2,3,5\}$. It certifies $\{12,13,18\}$ on both sides.
- Exactly one triple has different labeled counts, $\{0,1,5\}$. Its named singleton set is still the same.
- A has 53 attainable sets of certified rows. The unique largest set is $\{2,5,12,18\}$.
- B has 50 attainable sets. Its 16 largest sets have three rows apiece, and their union consists of all nine reachable rows. None belongs to all 16.
- A single tree can attain both optima. Ask 5. On zero, ask 2 and ask 3 only if the second answer is one. On one, ask 1 and then 0 or 4 according as its answer is zero or one. This tree certifies $\{3,13,18\}$ in B.

The following [complete results](evidence/seeds.json) count distinct success sets, including voluntary stops with an exact reader. Each optimal mask is an integer with one bit per certified row. The first four entries also have public generator names. The last two are additional regression examples.

| Pair | Rows | Tests | Budget | Best fixed | Reachable | Adaptive A / B | Number of optimal sets A / B |
|---|---:|---:|---:|---:|---:|---:|---:|
| same-rows | 22 | 6 | 3 | 3 | 9 | 4 / 3 | 1 / 16 |
| same-rows-seven | 22 | 7 | 3 | 2 | 9 | 5 / 4 | 1 / 26 |
| same-rows-wide | 22 | 8 | 3 | 3 | 10 | 4 / 5 | 22 / 1 |
| same-rows-narrow | 22 | 6 | 4 | 9 | 19 | 12 / 13 | 348 / 16 |
| first-six | 32 | 6 | 3 | 2 | 8 | 2 / 3 | 10 / 2 |
| other-six | 26 | 6 | 3 | 2 | 10 | 4 / 3 | 1 / 10 |

**A check that should fail.** Exchange the B responses of rows 12 and 13 by replacing its last column with `3843417`. The full word distribution stays unchanged. The named singleton sets still agree on every affordable subset. Of all 64 subsets, only $\{0,1,3,5\}$ now differs, losing row 12 and gaining row 13. The [negative control](evidence/geometry.json) catches checks restricted to the budget or to histograms.

## When the first measurement must change

The [18-row example](decision.py) reaches four by a fixed schedule on either side. With the first measurement prescribed, A can still reach four for any choice. B reaches four after each ordinary measurement but only three if the new measurement is bought first. Thus the optimal opening sets can differ while still sharing good choices.

A [separate 26-row pair](decision.py) also agrees on every fixed singleton set, every fixed profile and every labeled distribution through order two. Each best fixed schedule certifies two rows. With three purchases each arm can certify four. Here are the best counts after each prescribed initial test.

| Arm | 0 | 1 | 2 | 3 | 4 | 5 | Unique optimal set |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 3 | 4 | 2 | 3 | 2 | 3 | 2, 10, 15, 25 |
| B | 4 | 3 | 2 | 3 | 2 | 3 | 2, 10, 16, 24 |

A controller forced to use one common initial distribution can earn a sum of at most seven in expectation across both arms, even with unrestricted continuation. Taking 0 or 1 attains seven. With a uniform choice of arm and row, the exact regret is $1/52$. This applies when the first decision only sees the matched summaries. A controller with the full public response matrix may distinguish the arms before acting.

The [device check](constraints.py) realizes this [witness](evidence/decision.json) as a circuit and two optical designs. It can also be used as a family in the Python API.

```python
from probefork import Table
from probefork.realize import realize
from tools.rowcheck.decision import COLUMNS

family = realize(Table(26, COLUMNS), "aperture")
```

## What happened on the optical hold-out?

The target here is certification of the **entire clean response class**. Some archived menus have indistinguishable rows. For any row, its solve price is the best total count minus the best count among trees certifying it. The miss price is defined the same way with the opposite constraint. An infeasible constraint has infinite price. Any tree may stop, and a pure terminal class must be counted. All count-optimal strategies enter these definitions, irrespective of cost ties.

The [original path archives](../../results/paths) contain 76 panels with 11,264 menu and budget combinations. Over their 184,832 row conditions the census found 13,369 impossible, 14,801 costly, 42,898 optional and 113,764 mandatory. Across all policies the [independent replay](evidence/paths.json) checked 29,203,456 outcomes, 97,174,717 purchases and 18,215,312 certifications.

For the paired numerical selector `smol`, the primary optical comparison contains $320\times16\times2\times2\times12=245{,}760$ outcomes. Those factors are systems, equally weighted candidate rows, refined arms, budgets 3 and 4, and training seeds. The same systems and rows recur. The table is descriptive.

| Status before the policy starts | Outcomes | Certified | Missed |
|---|---:|---:|---:|
| Impossible within budget | 20,700 | 0 | 20,700 |
| Costly to include | 15,972 | 4,450 | 11,522 |
| Optional at the optimum | 48,804 | 27,057 | 21,747 |
| Mandatory at the optimum | 160,284 | 141,563 | 18,721 |
| Total | 245,760 | 173,070 | 72,690 |

Among the 51,990 misses initially reachable, 14,126 first became impossible after purchase one, 21,109 after two, 11,130 after three and 5,625 after four. Only the longer budget allows a fourth purchase. No still-feasible case was lost by an early stop for this policy.

Why do mandatory misses exceed total regret? A count optimum earns 186,684, consisting of the 160,284 mandatory outcomes and 26,400 optional ones. The selector earned 657 more optional outcomes and 4,450 costly ones. Thus the net shortfall is $18{,}721-657-4{,}450=13{,}614$. This calculation compares realized categories. Individual constraint prices cannot generally be summed. Against `smol_standard`, the paired selector earned 1,531 more mandatory and 593 more optional outcomes, and 261 fewer costly ones, for a net 1,863 more certificates.

[The C++ checker](spectrum.cpp) retains the attainable total scores and, for each score, the union of rows any tree can solve and the union any tree can miss. Combining two child scores uses all pairs with the required sum. The unions need not themselves be jointly attainable. A separate fixed-projection enumeration marks a row reachable after a prefix precisely when some affordable superset of that prefix certifies it. [The path reader](paths.py) checks policy consistency on equal public transcripts, legal splits and stops, exact survivors, first loss of feasibility and the single-row lower bound on regret. It imports neither the package nor the study implementation.

## Reproduce

Run in the source checkout with Python 3.11 or newer. The basic verification, the published numerical comparison and the finite population searches use the standard library. The default check also works in an isolated copy containing just `tools/rowcheck` and its evidence.

```sh
python -B -S -m tools.rowcheck
python -B -S -m tools.rowcheck --published
python -B -S -m tools.rowcheck --exhaustive
python -B -S -m unittest tools.rowcheck.test_rowcheck tools.rowcheck.test_reduction
```

The published comparison checks all numerical fields of [the device report](../../results/audit/rows.json). Run the following integration check with Icarus Verilog on `PATH` to replay device outputs, check the public coverage proofs and challenge the verifier with altered inputs. The [receipt](evidence/constraints.json) counts responses across base, A, B and control, including repeated ordinary tests. The simulator records are computational checks.

```sh
python -B -S -m tools.rowcheck --verilog
```

The archive replay needs NumPy 2 and a C++17 compiler. It verifies the [source ledger](../../results/audit/provenance/ledger.json) and each original path archive by SHA-256. The following check compares every published coverage array and the [classification](../../results/coverage/classification.csv) and [breakdown](../../results/coverage/breakdown.csv) tables. Use `--paths` alone to reconstruct the results without reading the coverage outputs.

```sh
python -B -m unittest tools.rowcheck.test_paths
python -B -m tools.rowcheck --against results/coverage
```

To compare a fresh run of the [study producer](../../experiments/coverage.py), use an empty output directory.

```sh
mkdir -p work
out=$(mktemp -d work/coverage-check.XXXXXX)
python -B -m experiments.coverage "$out"
python -B -m tools.rowcheck --against "$out"
```

The [replay evidence](evidence/paths.json) includes the primary optical counts for every policy family. Each panel digest covers the concatenated row-major signed-byte arrays `status`, `depth`, `solve_loss`, `miss_loss` and `first` in that order. The CSV digest uses lexicographically sorted records and fields with values converted to strings. Both are computed from original trajectories. Use [the individual modules](#inspect-the-first-example) to print full machine-readable records, for example `python -B -S -m tools.rowcheck.verify --case same-rows`.
