# What transfers to the final experiment?

The [five-test census](../../docs/census.md) found a striking property. At width five, all 60 trained numerical checkpoints always take a count-optimal final measurement when the surviving complete words are distinct, three test positions remain and the original library has one of the five sizes studied. We tested the boundary of that claim after training. We used the released checkpoints, the original public features and 12 corresponding initializations. All new results here are retrospective.

**At 16 rows and seven tests, 7 of 60 pass with budget three and 37 of 60 with budget four on distinct words. All 60 have counterexamples with three clean classes and at most six surviving rows.** The failure is avoidable within the same architecture. A [constructive one-unit policy](rule.md) attains the exact final decision for arbitrary class sizes. [Exactly two of the supplied coordinates](two.md) suffice, and a single hidden unit can implement the ordering throughout the supported range. On held-out optical traces a count-optimal last decision improved total certification while reducing unique IDs.

## Finite boundary

Each experiment returns one noiseless bit. Of the $N$ equally likely original rows, let $s$ survive. A clean class consists of all candidates agreeing on every available test. A final experiment earns the number of rows whose new survivor set is exactly a clean class. Both unique identifications and verified ambiguous sets count. For a split with side masses $w_i$ and class counts $k_i$,

$$
G=w_0 [k_0=1]+w_1 [k_1=1].
$$

Only splitting actions compete. For every menu with unequal gains, we require the largest logit among maximizers of $G$ to exceed the largest inferior logit **strictly**. Any priority then selects a maximizer. A zero margin fails this guarantee.

The following rows use $N=16$ and a prefix of splitting purchases. Width $m$ counts all tests. $D=m-B+1$ counts positions still unmeasured at the last purchase, including those now constant. The menus column counts decisive records after the reductions below. Passing is a worst-case condition.

| Width | Budget | $D$ | Menus with distinct words | Trained passing / 60 | Initial passing / 12 |
|---:|---:|---:|---:|---:|---:|
| 5 | 3 | 3 | 3 | 60 | 5 |
| 6 | 4 | 3 | 3 | 60 | 4 |
| 6 | 3 | 4 | 56 | 30 | 0 |
| 7 | 5 | 3 | 3 | 59 | 3 |
| 7 | 4 | 4 | 56 | **37** | 0 |
| 7 | 3 | 5 | 3,773 | **7** | 0 |
| 8 | 6 | 3 | 3 | 60 | 2 |
| 8 | 5 | 4 | 56 | 37 | 0 |
| 8 | 4 | 5 | 3,721 | 9 | 0 |

[All sizes and scopes](evidence/limits.csv) and [individual margins and witnesses](evidence/extrema.csv.gz) cover every integer $8\le N\le24$, $5\le m\le8$ and $3\le D\le\min(5,m-2)$ for distinct words. For $D=3$, widths five and six pass all 60 trained policies across all 17 sizes. The minimum trained margins there were 1.251 and 0.502. A width change alone can matter. Append two optional parity readings one at a time, each determined by the same three already measured bits. At a fixed five-row survivor set with exactly the same three active tests, `grid:179` has gaps +0.502, −0.168 and +1.032 at widths six, seven and eight. Only width-dependent normalization changes. See [all scores](evidence/padding.csv).

Four distinct survivors suffice for a failure. With $m=7,D=4$ use words `3,5,6,8` in low-bit-first order. Only the high bit isolates a row. The gap for `smol_standard:191` is −2.056. Two or three distinct survivors cannot have unequal split gains.

At $N=16$ we also test every triple of clean classes with a repeated word, and separately every repeated-word case through six survivors, including $D=2$. In the two main shapes, both searches give the same distribution of smallest failures.

| $D$ | Four survivors | Five | Six |
|---:|---:|---:|---:|
| 4 | 17 | 39 | 4 |
| 5 | 18 | 39 | 3 |

For example, `smol:101` passes the distinct-word sweep at $m=7,D=5$. On `0,15,16,16,16` four tests each isolate one row and the high bit certifies three. The optimal logit trails by 29.267. With three classes, even row entropy is optimal on the last purchase.

## One apparatus and a common optimal prefix

[The 16-row case](evidence/apparatus.json) has seven tests, 12 clean classes, a best fixed count of 7 and adaptive optimum of 9 with budget three. Take tests 0 and 1. The four possible states have sizes 6, 6, 2 and 2. The first two have gains $(1,0,2,0,0)$ and $(1,3,2,1,2)$ for tests 2 through 6. Both small states allow two certificates. This prefix therefore retains all nine attainable successes.

None of the [60 trained policies](evidence/handoff.csv) attains nine after that prefix. The counts were eight for 32 policies, seven for 13 and six for 15, even allowing favorable ties. Every policy has at least one negative margin of magnitude 0.396 or larger. If an oracle chooses all earlier splitting tests and resolves final ties favorably at each state, only 11 can reach nine. Without any forced prefix and using lowest-index priority, none reaches nine directly and seven do with one-step replanning.

The case was built adversarially. We selected two six-row states whose failure sets cover all trained checkpoints, permuted and complemented their tests and screened two additional two-row states for an optimal shared prefix. It is a witness to possibility. It cannot estimate frequency or rule out other optimal prefixes. Both the [circuit](evidence/handoff-circuit.json) and [apertures](evidence/handoff-optics.json) support real episode replay. On the prescribed prefix the portable seed 101 policy earns five IDs and two ties. The exact final rule earns four IDs and five ties.

A separate [matched intervention check](twins.md) isolates dependence on information beyond the measurement budget. On a 16-row pair with the same labelled laws through budget three, every fixed tree has the same value in both arms. The unforced paired selector `smol:239` earns five IDs on one and four on the other. With 24 rows and budget four, `smol:191` earns 13 and 11. These witnesses survive arbitrary priority and per-action score perturbations of 0.001.

[How small can this effect be?](null.md) For a policy insensitive to row order and sensor polarity, these matches and strict refinement require at least $2^B+4$ rows and $B+2$ tests for a count difference. Both bounds are sharp simultaneously. At budget four, the trained grid at seed 239 attains them on 20 rows and six tests.

## What the errors cost on actual paths

[The archive replay](evidence/trace_totals.csv) checks 2,728,448 trajectories across policies and panels. For the paired `smol` models on the primary optical hold-out, fix all earlier measurements and stops. There are 245,760 outcomes over 12 seeds, 320 systems, two upgraded arms, two budgets and 16 rows. We replayed every possible last split using complete public predictions.

| Final rule | IDs | Verified ties | Total | Change in percentage points, descriptive 95% interval |
|---|---:|---:|---:|---:|
| Archived | 98,893 | 74,177 | 173,070 | — |
| Maximize count | 98,110 | 76,721 | 174,831 | +0.717 [0.522, 0.925] |
| Preserve every prior ID | 99,117 | 74,336 | 173,453 | +0.156 [0.055, 0.292] |
| Preserve every prior certificate | 99,117 | 74,245 | 173,362 | +0.119 [0.021, 0.252] |

The count improvement was positive in all 12 seeds. It came mostly from states containing repeated words, which accounted for 1,716 of 1,761 additional certificates. Unique IDs **fell** by 0.319 points [−0.499, −0.141]. Every count-maximizing repair must lose at least 1,007 previous IDs, partly offset by 224 new ones. The [two constrained rules and exact tradeoff](rule.md) show how different objectives alter the choice. [Estimates](evidence/frontier.json) use 10,000 crossed resamples of whole seeds and whole systems with both arms, budgets and all rows together, random seed 81281. [Per-system evidence](evidence/frontier.csv.gz) is available. These descriptive results are conditional on the original prefixes and reward. We did no new training.

## How the check works

1. Project survivors to the $r\le D$ active positions, keeping duplicate splits. A decisive distinct-word menu has a test isolating one word. Orient it as the high bit, complement the other bits to zero on that word, and enumerate every subset of the lower half modulo coordinate permutations. Thus $s\le2^{r-1}+1$ suffices.
2. For repeated words with $K$ clean classes, sort their positive integer masses. Put the first class on the zero side of each test and enumerate every multiset of $r$ nonempty subsets of the other $K-1$ classes. Keep distinct class words. Two classes always resolve completely.
3. [Integer side descriptors](model.py) determine every input and gain. Collapse duplicate sets of these action records. Repeated cuts still affect the descriptors. The original $N,m$ enter the 34 features, even for inactive positions. [An independent enumeration](crosscheck.py) checks 149,419 anchored assignments against the 8,081 retained representatives and 3,102 public feature vectors.
4. A splitting prefix requires $s\le N-(m-D)$. This bound is sufficient in the binary table class. Give each previous purchase one excluded row with that single prefix bit set. Remaining excluded rows can use any nonzero prefix. There is room outside the residual cube for distinct rows throughout the sweep. The `arbitrary` tables also allow paid nonsplitting prefix steps. The class includes tables the procedural filters may reject. Any failure is a statement about the specified class. The explicit physical examples are separately verified.

[The extrema](evidence/extrema.csv.gz) encode representative words as decimal integers separated by dots. `first` minimizes survivor count within the specified scope, then gap. `worst` minimizes gap. Blank pass counts mean there was no decisive menu. [The score ledger](evidence/scores.csv) hashes the sorted float32 feature bank and logits for each shape. Every identical input gets a single score. The 16-row banks are archived in `width5.npz` through `width8.npz`. An independent binary64 readout from trained weights changed no strict pass decision there. These are finite checks with a specified score convention. They give no guarantee for other arithmetic, broader menus or new training runs.

## Run offline

From the repository root, the physical examples and exact final rule use only the standard library. A policy can call the latter before observing the last outcome.

```python
from tools.suffix.control import choose_final
from tools.suffix.examples import challenge

table = challenge()
live = table.survivors(((0, 0), (1, 0)))
assert choose_final(table, live) == 4
assert choose_final(table, live, incumbent=2, preserve="ids") == 2
```

The source checkout includes all evidence. The default replay uses NumPy 2 and the released archives. The independent binary64 calculation also needs safetensors. The complete check needs the [training dependencies](../../pyproject.toml) and optionally Icarus Verilog. It recomputes every sweep entry and every guarded choice. Bitwise float32 reproduction may require the original CPU and PyTorch build.

```sh
python -B -S -m tools.suffix.examples
python -B -m pytest -q tools/suffix
python -B -m tools.suffix.replay
python -B -m tools.suffix.replay --double
python -B -m tools.suffix.replay --weights --verilog
python -B -m tools.suffix.null --weights --verilog
```

[Evidence and regeneration instructions](evidence/README.md) · [Recorded full run](evidence/replay.json) · [Tests](test_suffix.py) · [Policy comparison](handoff.py) · [Generation and finite audit](bounds.py) · [Archive check](archives.py) · [Credit analysis](frontier.py)
